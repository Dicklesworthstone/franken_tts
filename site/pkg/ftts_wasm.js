/* @ts-self-types="./ftts_wasm.d.ts" */

/**
 * Model bytes accumulated directly inside wasm linear memory, a slice at a time.
 *
 * # Why this exists
 *
 * Passing the artifact as a `Vec<u8>` makes wasm-bindgen copy it out of the JS `ArrayBuffer`
 * into linear memory, so a 1.3 GB model is **live twice** at the moment of construction. Desktop
 * Chrome absorbs 2.6 GB; an iPhone does not — the tab is reclaimed and the page "crashes while
 * loading". Streaming OPFS slices straight into a buffer that already lives in wasm keeps the JS
 * heap at one slice and the artifact at exactly one copy.
 *
 * Capacity is reserved once, exactly, up front. That is the load-bearing detail: a `Vec` that
 * grows by doubling would transiently hold 1.3 GB *plus* its 2.6 GB successor while copying —
 * worse than the problem being solved. `try_reserve_exact` also turns an allocation failure into
 * a thrown error naming the number of bytes, rather than the opaque `unreachable` a wasm abort
 * shows the user.
 * # Why the two files are staged in sequence rather than together
 *
 * The order is the whole optimization. Staging both raw files first and hydrating afterwards
 * means that at the moment the codec finishes widening, THREE allocations are live at once:
 *
 * ```text
 * artifact raw   1.31 GB   (staged, still untouched)
 * codec raw      0.68 GB   (source, not yet droppable)
 * codec f32     ~1.36 GB   (CodecCheckpoint owns Vec<f32> for every tensor)
 *                =======
 * peak          ~3.35 GB
 * ```
 *
 * Dropping the codec source after the fact does not help: the peak has already happened. iOS
 * Safari reclaims the tab somewhere below that, which is why the page died the instant it said
 * "hydrating" even though the download had just succeeded.
 *
 * Hydrating the codec BEFORE the artifact is staged removes the largest term from the peak
 * instead of from the aftermath:
 *
 * ```text
 * phase 1   codec raw 0.68 + codec f32 1.36  = 2.04 GB, then the source drops -> 1.36 GB
 * phase 2   codec f32 1.36 + artifact 1.31   = 2.67 GB
 * ```
 *
 * 2.67 GB against 3.35 GB, and nothing is ever read twice. The caller therefore drives:
 * `new(codec_bytes)` -> `push_codec` xN -> `finish_codec()` -> `reserve_fttsq(bytes)` ->
 * `push_fttsq` xN -> `WasmEngine::from_staging`. Each step refuses to run out of order.
 */
export class ModelStaging {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ModelStagingFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_modelstaging_free(ptr, 0);
    }
    /**
     * Bytes accepted so far, so the caller can drive a progress bar without tracking it twice.
     *
     * Counts the retired codec source rather than the live buffer, so the number keeps rising
     * across the phase boundary instead of collapsing when the source is freed.
     * @returns {number}
     */
    filled() {
        const ret = wasm.modelstaging_filled(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Hydrate the talker from the staged artifact, then RELEASE the artifact.
     *
     * The ordering step, and the reason this is a separate call rather than part of the final
     * assembly. Building the fused int8 tables is what makes the artifact's 0.69 GB hot prefix
     * dead — and wasm memory only ever grows, so the hole that release leaves is worth exactly
     * whatever gets allocated after it. Running this BEFORE the codec is staged lets the codec's
     * 0.46 GB of source and 0.457 GB of checkpoint land INSIDE that hole rather than on top of
     * it. With the codec first, the same work peaked at 2.10 GB.
     *
     * # Errors
     *
     * Throws when staging is incomplete, the prefix does not match the artifact's own declared
     * layout, or hydration fails — each named.
     *
     * Gated off unix like `finish_codec` below: [`HydratedArtifact`] is the byte-oriented
     * loader's product and exists only where there is no filesystem.
     */
    finish_artifact() {
        const ret = wasm.modelstaging_finish_artifact(this.__wbg_ptr);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Parse and widen the codec, then free its source bytes.
     *
     * This is the phase boundary. After it returns, the 0.68 GB of BF16 is gone and only the
     * widened checkpoint remains, so the artifact can be staged against a much lower floor.
     *
     * # Errors
     *
     * Throws when the staged bytes are short of what was reserved, or when the checkpoint does
     * not parse.
     *
     * Gated off unix for the same reason as the constructors below: `SafetensorsFile::from_bytes`
     * is the byte-oriented loader that exists only where there is no filesystem. Native hosts go
     * through the CLI's path-based loader instead, so this arm simply does not exist there — and
     * the workspace's `--all-targets` check compiles this crate natively, which is what caught it.
     */
    finish_codec() {
        const ret = wasm.modelstaging_finish_codec(this.__wbg_ptr);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Reserve exact room for the codec checkpoint, the first file staged.
     *
     * The artifact is deliberately NOT reserved here — see the type-level note. Reserving it now
     * would put its 1.31 GB back into the codec-hydration peak and undo the whole point.
     *
     * # Errors
     *
     * Throws when linear memory cannot be reserved, naming the byte count that failed — the
     * honest signal on a device that simply does not have the memory.
     */
    constructor() {
        const ret = wasm.modelstaging_new();
        this.__wbg_ptr = ret;
        ModelStagingFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Hand over one codec tensor's little-endian f32 bytes, widened on arrival.
     *
     * There is no staged file and no reservation. The codec used to arrive as a 0.46 GB
     * safetensors buffer that a 0.457 GB checkpoint was then built out of — paying for the same
     * weights twice, in a heap that can never shrink. Tensor by tensor, the caller's chunk is
     * widened and released immediately, so the peak is the finished set plus one tensor.
     *
     * # Errors
     *
     * Throws once the codec is hydrated, for duplicate tensor names, non-finite values,
     * or when the byte count is not a whole number of f32.
     * @param {string} name
     * @param {Uint8Array | number[]} bytes
     */
    push_codec_tensor(name, bytes) {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(bytes, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.modelstaging_push_codec_tensor(this.__wbg_ptr, ptr0, len0, ptr1, len1);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Append one slice of the artifact, in order.
     *
     * # Errors
     *
     * Throws if the slice would exceed the reserved capacity, or if no reservation was made.
     * @param {Uint8Array | number[]} chunk
     */
    push_fttsq(chunk) {
        const ptr0 = passArray8ToWasm0(chunk, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.modelstaging_push_fttsq(this.__wbg_ptr, ptr0, len0);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Reserve exact room for the artifact.
     *
     * # Why this no longer insists the codec goes first
     *
     * It used to, because the codec's source was the whole 0.68 GB file and holding it beside the
     * artifact restored a ~3.35 GB peak. Both halves of that changed. The caller now stages only
     * the codec's DECODER (~0.46 GB, since every tensor `CodecCheckpoint` reads is `decoder.*`),
     * and the artifact is now a hot prefix rather than the whole file — so holding both is
     * ~1.15 GB, below the peak the old ordering reached anyway.
     *
     * Ordering now matters for a different reason, and it points the other way. wasm memory can
     * only grow, so a freed buffer is not returned; it is a hole, and a hole is only worth having
     * where something later can land in it. The codec's source is freed the moment the checkpoint
     * is built, and the checkpoint is ~0.04 GB — so that 0.46 GB hole wants to be the LAST large
     * allocation, where the talker's 0.34 GB of widened tensors can reuse it. Reserving the
     * artifact first puts it there. Codec-first instead committed the hole before the artifact
     * ever grew, and the artifact could not fit in it, so the page paid for both.
     *
     * Measured: 1.64 GB committed codec-first, and the artifact streamed while already carrying
     * ~1.19 GB — which is the phase an iPhone died in.
     *
     * # Errors
     *
     * When the reservation fails.
     * @param {number} fttsq_bytes
     */
    reserve_fttsq(fttsq_bytes) {
        const ret = wasm.modelstaging_reserve_fttsq(this.__wbg_ptr, fttsq_bytes);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Reserve the talker/speaker prefix of a combined artifact. The cold text table and
     * both codec classes must form a trailing suffix; legacy codec-first bundles are refused.
     * The caller verifies deferred sections and streams the exact F32 decoder tensors only
     * after [`ModelStaging::finish_artifact`] has released this prefix.
     *
     * # Errors
     *
     * As [`ModelStaging::reserve_fttsq_hot_prefix`]. The directory is rechecked by hydration.
     * @param {number} hot_bytes
     * @param {bigint} full_bytes
     */
    reserve_fttsq_bundle_prefix(hot_bytes, full_bytes) {
        const ret = wasm.modelstaging_reserve_fttsq_bundle_prefix(this.__wbg_ptr, hot_bytes, full_bytes);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Reserve room for the artifact's HOT PREFIX only, leaving the cold text embedding on disk.
     *
     * The cold section is 622 MB — 47% of the artifact — and an utterance touches a few hundred
     * of its 4 KB rows. A native host pays for only those rows because it maps the file; wasm has
     * no mapping, and its heap is grow-only, so every staged byte is resident for the life of the
     * page. On a device with a ~2 GB per-tab ceiling that ballast is the difference between
     * running and being killed.
     *
     * `hot_bytes` must be exactly the artifact's cold-section offset. It is not taken on trust:
     * hydration re-derives it from the staged directory and refuses a mismatch, so a caller that
     * truncates at the wrong place gets a named error instead of silently wrong tensors.
     *
     * # Errors
     *
     * As [`ModelStaging::reserve_fttsq`].
     * @param {number} hot_bytes
     * @param {bigint} full_bytes
     */
    reserve_fttsq_hot_prefix(hot_bytes, full_bytes) {
        const ret = wasm.modelstaging_reserve_fttsq_hot_prefix(this.__wbg_ptr, hot_bytes, full_bytes);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
}
if (Symbol.dispose) ModelStaging.prototype[Symbol.dispose] = ModelStaging.prototype.free;

/**
 * The loaded model: talker+microdecoder from the canonical artifact, codec from the raw
 * speech-tokenizer checkpoint, tokenizer from its three text files.
 *
 * Gated off unix with the rest of the byte-oriented surface: native hosts run the CLI's
 * engine, and the workspace `--all-targets` check compiles this crate natively.
 */
export class WasmEngine {
    static __wrap(ptr) {
        const obj = Object.create(WasmEngine.prototype);
        obj.__wbg_ptr = ptr;
        WasmEngineFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmEngineFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmengine_free(ptr, 0);
    }
    /**
     * Enroll a voice from mono 24 kHz PCM in `[-1, 1]`; returns the 1,024-float x-vector.
     *
     * The reference is denoised first with the embedded FastEnhancer-S port — the same
     * automatic cleanup the CLI applies — so a laptop-mic recording enrolls without its
     * room hiss. Use [`WasmEngine::enroll_raw`] to skip cleanup.
     *
     * The speaker encoder hydrates lazily from the artifact on first use and is cached,
     * as is the denoiser.
     *
     * # Errors
     *
     * Throws before cleanup if PCM is too short, exceeds sixty seconds at 24 kHz,
     * or contains a non-finite sample; also propagates hydration failures.
     * @param {Float32Array | number[]} pcm
     * @returns {Float32Array}
     */
    enroll(pcm) {
        const ptr0 = passArrayF32ToWasm0(pcm, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmengine_enroll(this.__wbg_ptr, ptr0, len0);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v2 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v2;
    }
    /**
     * Enroll exactly the PCM given, with no noise cleanup.
     *
     * # Errors
     *
     * Throws before encoder work if PCM is too short, exceeds sixty seconds at
     * 24 kHz, or contains a non-finite sample; also propagates hydration failures.
     * @param {Float32Array | number[]} pcm
     * @returns {Float32Array}
     */
    enroll_raw(pcm) {
        const ptr0 = passArrayF32ToWasm0(pcm, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmengine_enroll_raw(this.__wbg_ptr, ptr0, len0);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v2 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v2;
    }
    /**
     * Hydrate from bytes already resident in wasm memory, consuming the staging buffer.
     *
     * The streaming counterpart of [`WasmEngine::new`]: identical hydration, but the artifact is
     * moved rather than copied, so the peak is one copy instead of two.
     *
     * # Errors
     *
     * Throws when staging is incomplete, or with the failing hydration stage named.
     * @param {ModelStaging} staging
     * @param {string} vocab_json
     * @param {string} merges_txt
     * @param {string} tokenizer_config_json
     * @returns {WasmEngine}
     */
    static from_staging(staging, vocab_json, merges_txt, tokenizer_config_json) {
        let ptr0, ptr1, len1, ptr2, len2, ptr3, len3;
        try {
            _assertClass(staging, ModelStaging);
            ptr0 = staging.__destroy_into_raw();
            ptr1 = passStringToWasm0(vocab_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passStringToWasm0(merges_txt, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passStringToWasm0(tokenizer_config_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len3 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) wasm.__wbg_modelstaging_free(ptr0, 1);
            throw e;
        }
        const ret = wasm.wasmengine_from_staging(ptr0, ptr1, len1, ptr2, len2, ptr3, len3);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return WasmEngine.__wrap(ret[0]);
    }
    /**
     * Hydrate the engine from in-memory buffers.
     *
     * `fttsq` is the canonical quantized artifact (digest-verified here before any tensor is
     * read); `codec` is `speech_tokenizer/model.safetensors`; the three strings are the
     * tokenizer files, byte-for-byte as pulled.
     *
     * # Errors
     *
     * Throws with the failing stage named: artifact verification, codec parse, hydration, or
     * tokenizer construction.
     * @param {Uint8Array | number[]} fttsq
     * @param {Uint8Array | number[]} codec
     * @param {string} vocab_json
     * @param {string} merges_txt
     * @param {string} tokenizer_config_json
     */
    constructor(fttsq, codec, vocab_json, merges_txt, tokenizer_config_json) {
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4;
        try {
            ptr0 = passArray8ToWasm0(fttsq, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(codec, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passStringToWasm0(vocab_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passStringToWasm0(merges_txt, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len3 = WASM_VECTOR_LEN;
            ptr4 = passStringToWasm0(tokenizer_config_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len4 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 1, 1); }
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmengine_new(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        WasmEngineFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Install a synchronous cancellation probe for the next synthesis call.
     *
     * The probe must return a boolean: `true` interrupts preparation, prefill, or
     * generation at the next checkpoint. A thrown exception or non-boolean result
     * also stops synthesis. Individual kernels are not preempted.
     *
     * A browser can read a request-owned `SharedArrayBuffer` flag here even while
     * the worker's event loop is occupied by Wasm. The flag is separate from the
     * engine's linear memory, so the serial engine can keep its unshared memory.
     * Install immediately before synthesis and clear with `undefined` after its
     * Promise settles. The probe must not call back into the borrowed engine.
     * @param {Function | null} [should_cancel]
     */
    set_cancellation_probe(should_cancel) {
        wasm.wasmengine_set_cancellation_probe(this.__wbg_ptr, isLikeNone(should_cancel) ? 0 : addToExternrefTable0(should_cancel));
    }
    /**
     * Enables canonical cross-target RMSNorm arithmetic (frankentts-p16p / DISC-006): the
     * norm scale computes through f64 so arm64 FMA contraction cannot shift bits relative
     * to wasm. Off by default — default-route numerics are untouched.
     * @param {boolean} enabled
     */
    set_canonical_norm(enabled) {
        wasm.wasmengine_set_canonical_norm(this.__wbg_ptr, enabled);
    }
    /**
     * Enables the DISC-006 cross-target seam taps (frankentts-p16p): one `console.error` line
     * per generated frame carrying hashes of the tensors that cross engine seams. Off by
     * default — a normal visitor's console never sees them.
     * @param {boolean} enabled
     */
    set_debug_taps(enabled) {
        wasm.wasmengine_set_debug_taps(this.__wbg_ptr, enabled);
    }
    /**
     * Synthesize `text` with a 1,024-float speaker vector; returns mono 24 kHz PCM in
     * `[-1, 1]`.
     *
     * The production sampling stack (seeded, deterministic per build+seed) drives both the
     * talker and the subtalker, exactly as the CLI's `say`. `max_frames` bounds runaway
     * generation; 0 selects the CLI's text-proportional backstop and default frame cap.
     * The native context ceiling and modeled allocation budget apply to every request.
     * `language` accepts a canonical name or two-letter ISO alias. Omission preserves
     * English; `auto` selects the model's automatic-language prompt. It conditions the
     * target text independently of the speaker vector's reference language.
     *
     * # Errors
     *
     * Throws on an unsupported language, ill-shaped speaker vector, text preparation
     * failure, an admission rejection, a decode error, or a frame limit reached before
     * end-of-speech.
     * Partial audio is never returned as success. Language validation precedes model work.
     * @param {string} text
     * @param {Float32Array | number[]} speaker
     * @param {bigint} seed
     * @param {number} max_frames
     * @param {string | null} [language]
     * @returns {Float32Array}
     */
    synthesize(text, speaker, seed, max_frames, language) {
        const val4 = BigInt.asIntN(64, seed);
        const val5 = +max_frames;
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passStringToWasm0(text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(speaker, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = isLikeNone(language) ? 0 : passStringToWasm0(language, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmengine_synthesize(this.__wbg_ptr, ptr0, len0, ptr1, len1, val4, val5, ptr2, len2);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v6 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v6;
    }
    /**
     * Stream mono 24 kHz PCM while retaining the loaded engine for later calls.
     *
     * `on_frame` runs before preparation and after each generated frame. Its
     * `Float32Array` is empty until a codec packet is ready. Awaiting its Promise lets a worker
     * process cancellation and apply playback backpressure on serial builds too.
     * Reject the Promise to stop generation. Each nonempty array is an owned
     * copy that JavaScript may transfer without retaining Wasm memory.
     * The final partial packet is delivered before this Promise resolves.
     * The engine stays exclusively borrowed until the Promise settles. Call
     * other engine methods after that point; callbacks use the supplied samples
     * and external JavaScript state while generation is active.
     *
     * # Errors
     *
     * Uses the same admission, language, frame-limit and codec checks as
     * [`WasmEngine::synthesize_with_text_rows`]. A callback rejection or engine
     * error rejects the utterance, even when earlier packets were delivered.
     * @param {string} text
     * @param {Float32Array | number[]} speaker
     * @param {bigint} seed
     * @param {number} max_frames
     * @param {Uint8Array | number[]} text_rows
     * @param {number} packet_frames
     * @param {string | null | undefined} language
     * @param {Function} on_frame
     * @returns {Promise<void>}
     */
    synthesize_stream(text, speaker, seed, max_frames, text_rows, packet_frames, language, on_frame) {
        const val5 = BigInt.asIntN(64, seed);
        const val6 = +max_frames;
        const val7 = +packet_frames;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3;
        try {
            ptr0 = passStringToWasm0(text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(speaker, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray8ToWasm0(text_rows, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = isLikeNone(language) ? 0 : passStringToWasm0(language, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len3 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmengine_synthesize_stream(this.__wbg_ptr, ptr0, len0, ptr1, len1, val5, val6, ptr2, len2, val7, ptr3, len3, on_frame);
        return ret;
    }
    /**
     * Stream speech with an imported voice while retaining its full ICL conditioning.
     *
     * The callback contract is identical to [`Self::synthesize_stream`]. An empty callback
     * before and after each reference frame keeps priming cancellable on serial browsers;
     * only newly generated PCM is delivered. Keep `voice` alive until the Promise settles.
     *
     * # Errors
     *
     * Uses the same checks as [`Self::synthesize_voice_with_text_rows`]. Callback rejection
     * drops the utterance's private generator and codec state, leaving the engine reusable.
     * @param {string} text
     * @param {WasmVoice} voice
     * @param {bigint} seed
     * @param {number} max_frames
     * @param {Uint8Array | number[]} text_rows
     * @param {number} packet_frames
     * @param {string | null | undefined} language
     * @param {Function} on_frame
     * @returns {Promise<void>}
     */
    synthesize_voice_stream(text, voice, seed, max_frames, text_rows, packet_frames, language, on_frame) {
        _assertClass(voice, WasmVoice);
        const val4 = BigInt.asIntN(64, seed);
        const val5 = +max_frames;
        const val6 = +packet_frames;
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passStringToWasm0(text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(text_rows, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = isLikeNone(language) ? 0 : passStringToWasm0(language, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmengine_synthesize_voice_stream(this.__wbg_ptr, ptr0, len0, voice.__wbg_ptr, val4, val5, ptr1, len1, val6, ptr2, len2, on_frame);
        return ret;
    }
    /**
     * Buffered synthesis with all conditioning from an imported `.ftvoice` or `.spk`.
     *
     * A transcript-backed voice uses the native streaming ICL prompt and primes the codec
     * with its reference codes. Reference audio is discarded, never included in the result.
     * `text_rows` must match [`Self::text_row_ids_for_voice`] for this text and voice.
     *
     * # Errors
     *
     * Uses the same request, admission, and completion checks as vector synthesis.
     * @param {string} text
     * @param {WasmVoice} voice
     * @param {bigint} seed
     * @param {number} max_frames
     * @param {Uint8Array | number[]} text_rows
     * @param {number} packet_frames
     * @param {string | null} [language]
     * @returns {Float32Array}
     */
    synthesize_voice_with_text_rows(text, voice, seed, max_frames, text_rows, packet_frames, language) {
        _assertClass(voice, WasmVoice);
        const val4 = BigInt.asIntN(64, seed);
        const val5 = +max_frames;
        const val6 = +packet_frames;
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passStringToWasm0(text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(text_rows, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = isLikeNone(language) ? 0 : passStringToWasm0(language, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmengine_synthesize_voice_with_text_rows(this.__wbg_ptr, ptr0, len0, voice.__wbg_ptr, val4, val5, ptr1, len1, val6, ptr2, len2);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v7 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v7;
    }
    /**
     * [`WasmEngine::synthesize`] for an engine whose artifact omits the cold text embedding.
     *
     * Supply the distinct rows returned by [`WasmEngine::text_row_ids`], in order.
     * A BF16 artifact uses concatenated two-byte elements. An elided Q8 artifact
     * uses concatenated signed-byte rows followed by the corresponding f32 scale rows.
     *
     * # Errors
     *
     * As [`WasmEngine::synthesize`], plus a refusal when the rows do not match the ids or
     * `packet_frames` exceeds the shared native/browser codec packet ceiling.
     * @param {string} text
     * @param {Float32Array | number[]} speaker
     * @param {bigint} seed
     * @param {number} max_frames
     * @param {Uint8Array | number[]} text_rows
     * @param {number} packet_frames
     * @param {string | null} [language]
     * @returns {Float32Array}
     */
    synthesize_with_text_rows(text, speaker, seed, max_frames, text_rows, packet_frames, language) {
        const val5 = BigInt.asIntN(64, seed);
        const val6 = +max_frames;
        const val7 = +packet_frames;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3;
        try {
            ptr0 = passStringToWasm0(text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(speaker, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray8ToWasm0(text_rows, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = isLikeNone(language) ? 0 : passStringToWasm0(language, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len3 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmengine_synthesize_with_text_rows(this.__wbg_ptr, ptr0, len0, ptr1, len1, val5, val6, ptr2, len2, val7, ptr3, len3);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v8 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v8;
    }
    /**
     * The cold-text-embedding ids this exact text will need, in the order the rows must arrive.
     *
     * The caller reads these rows out of the artifact itself (in the browser: out of OPFS) and
     * hands them to [`WasmEngine::synthesize_with_text_rows`]. Ids come from the engine rather
     * than from the caller's own tokenization on purpose — the two must agree exactly, and the
     * only way to guarantee that is to ask the tokenizer that will actually run.
     *
     * # Errors
     *
     * Throws when text preparation fails or the prepared text exceeds the utterance limit.
     * @param {string} text
     * @returns {Uint32Array}
     */
    text_row_ids(text) {
        const ptr0 = passStringToWasm0(text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmengine_text_row_ids(this.__wbg_ptr, ptr0, len0);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v2 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v2;
    }
    /**
     * Cold rows for the target and an imported voice's exact reference transcript.
     *
     * The same wrapper/tokenizer and context geometry are used by voice synthesis.
     * Rows are sorted and distinct, matching [`Self::text_row_ids`]. The optional
     * language selects the exact prompt-header size; omitted language is English.
     * Pass the same `max_frames` cap to synthesis so memory admission is identical;
     * omitting it or passing zero uses the shared default and text heuristic.
     *
     * # Errors
     *
     * Throws for invalid language, text, or an ICL prompt exceeding the model context.
     * @param {string} text
     * @param {WasmVoice} voice
     * @param {string | null} [language]
     * @param {number | null} [max_frames]
     * @returns {Uint32Array}
     */
    text_row_ids_for_voice(text, voice, language, max_frames) {
        _assertClass(voice, WasmVoice);
        const val3 = +(isLikeNone(max_frames) ? Number.MAX_SAFE_INTEGER : (max_frames) >>> 0);
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(language) ? 0 : passStringToWasm0(language, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmengine_text_row_ids_for_voice(this.__wbg_ptr, ptr0, len0, voice.__wbg_ptr, ptr1, len1, val3);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v4 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v4;
    }
}
if (Symbol.dispose) WasmEngine.prototype[Symbol.dispose] = WasmEngine.prototype.free;

/**
 * Validated, immutable synthesis conditioning from a portable `.ftvoice` or raw `.spk`.
 *
 * The original file remains owned by JavaScript for lossless save/export. Rust keeps only
 * the conditioning it needs: a QUALITY pack retains its transcript and reference codes;
 * embedding-only packs and legacy vectors remain quick voices. No model is loaded by import.
 */
export class WasmVoice {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmVoiceFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmvoice_free(ptr, 0);
    }
    /**
     * Import a digest-verified voice pack or a finite 1,024-float little-endian vector.
     *
     * QUICK packs may retain transcript metadata without codec codes; like native
     * synthesis, these use only the speaker embedding. Codes require a nonempty
     * transcript and always select ICL, never an embedding-only fallback.
     *
     * # Errors
     *
     * Throws for oversized, corrupt, incompatible, or incomplete voice conditioning.
     * @param {Uint8Array | number[]} bytes
     */
    constructor(bytes) {
        const ptr0 = passArray8ToWasm0(bytes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmvoice_new(ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        WasmVoiceFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * An owned copy for visualization; using this alone intentionally omits ICL conditioning.
     * @returns {Float32Array}
     */
    speaker_vector() {
        const ret = wasm.wasmvoice_speaker_vector(this.__wbg_ptr);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Whether synthesis must use this voice's transcript-backed reference continuation.
     * @returns {boolean}
     */
    uses_reference() {
        const ret = wasm.wasmvoice_uses_reference(this.__wbg_ptr);
        return ret !== 0;
    }
}
if (Symbol.dispose) WasmVoice.prototype[Symbol.dispose] = WasmVoice.prototype.free;

/**
 * Sizes the team once the Workers that will serve it have confirmed they are parked.
 *
 * `partitions` counts the dispatcher too, so pass `readyWorkers + 1`. Anything <= 1 arms
 * nothing and the engine runs serially — the correct outcome on a browser without
 * `SharedArrayBuffer`, and on one where every Worker failed to start.
 * @param {number} partitions
 */
export function arm_worker_team(partitions) {
    wasm.arm_worker_team(partitions);
}

/**
 * Times the per-frame kernel schedule at the model's real shapes; returns a JSON report.
 *
 * This is the Spike-B RTF proxy: one talker step (28 layers x fused qkv/o/gate_up/down at
 * m=1) plus fifteen sequential microdecoder steps (5 layers each), all through the same
 * `linear_q8` the armed route dispatches. Codec cost is excluded (its dense fall-through is
 * BLAS-on-macOS, scalar here) — the report says so rather than pretending.
 * @param {number} rounds
 * @returns {string}
 */
export function bench_frame_kernels(rounds) {
    let deferred1_0;
    let deferred1_1;
    try {
        const ret = wasm.bench_frame_kernels(rounds);
        deferred1_0 = ret[0];
        deferred1_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
    }
}

/**
 * Times one int4 GEMV at a real model reduction length.
 *
 * Implements the Gate (a) measurement hook for Wasm, allowing direct A/B benchmarking
 * against [`bench_int8_gemv`]. Per Doctrine #2, int4 microdecoder routing is prohibited
 * unless Gate (a) shows an end-to-end speedup over Q8.
 * @param {number} k
 * @param {number} n
 * @param {number} rounds
 * @returns {number}
 */
export function bench_int4_gemv(k, n, rounds) {
    const ret = wasm.bench_int4_gemv(k, n, rounds);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return ret[0];
}

/**
 * Times one int8 GEMV at a real model reduction length and returns nanoseconds per dot.
 *
 * A kernel benchmark rather than an end-to-end one on purpose: it isolates the thing the SIMD
 * island changes, needs no 2 GB model, and runs in a second. `tier` takes the route names from
 * [`ftts_kernels::int8::Int8Tier::as_str`] so a caller can A/B `scalar` against `wasm-simd128`
 * in the same process — same allocator, same warm caches, same engine — which is the only way
 * the ratio means anything.
 *
 * Timing is the caller's job: wasm has no clock, so this returns after `rounds` passes and the
 * JS side divides by its own `performance.now()` delta.
 *
 * # Errors
 *
 * Throws when `tier` is not a route this build can execute.
 * @param {string} tier
 * @param {number} k
 * @param {number} n
 * @param {number} rounds
 * @returns {number}
 */
export function bench_int8_gemv(tier, k, n, rounds) {
    const val2 = +k;
    const val3 = +n;
    const val4 = +rounds;
    const ptr0 = passStringToWasm0(tier, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.bench_int8_gemv(ptr0, len0, val2, val3, val4);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return ret[0];
}

/**
 * Routes Rust panics to `console.error` with the real message and location — without this a
 * release-wasm panic surfaces as an opaque `RuntimeError: unreachable`.
 */
export function install_panic_hook() {
    wasm.install_panic_hook();
}

/**
 * Which int4 route this build dispatches in the browser.
 * @returns {string}
 */
export function int4_route() {
    let deferred1_0;
    let deferred1_1;
    try {
        const ret = wasm.int4_route();
        deferred1_0 = ret[0];
        deferred1_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
    }
}

/**
 * Which int8 route this build actually dispatches in the browser.
 *
 * Exposed because the browser has no environment variables and no `robot backends`: without a
 * way to ask, a wasm build that silently fell back to the scalar loop would look exactly like
 * one running the SIMD128 island, and that difference is most of the frame time.
 * @returns {string}
 */
export function int8_route() {
    let deferred1_0;
    let deferred1_1;
    try {
        const ret = wasm.int8_route();
        deferred1_0 = ret[0];
        deferred1_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
    }
}

/**
 * The 1,024-float x-vector of a built-in voice.
 *
 * # Errors
 *
 * Throws when the name is not a built-in.
 * @param {string} name
 * @returns {Float32Array}
 */
export function preset_vector(name) {
    const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.preset_vector(ptr0, len0);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v2 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
    return v2;
}

/**
 * Names and one-line characters of the built-in voices, as JSON.
 * @returns {string}
 */
export function presets() {
    let deferred1_0;
    let deferred1_1;
    try {
        const ret = wasm.presets();
        deferred1_0 = ret[0];
        deferred1_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
    }
}

/**
 * Publishes the control block Workers park on, before the team has a size.
 *
 * Call from the engine Worker — never the page's main thread, where `atomic.wait` traps. Each
 * Worker then instantiates this same module against the same `WebAssembly.Memory` and calls
 * [`worker_loop_entry`] with its index. Once they report parked, call [`arm_worker_team`] with
 * the count that actually started.
 */
export function publish_team_block() {
    wasm.publish_team_block();
}

/**
 * Canonical target-language choices, including `auto`, as a JSON array.
 * @returns {string}
 */
export function synthesis_languages() {
    let deferred1_0;
    let deferred1_1;
    try {
        const ret = wasm.synthesis_languages();
        deferred1_0 = ret[0];
        deferred1_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
    }
}

/**
 * Status of the Doctrine #2 double-gate for Wasm int4 microdecoder routing.
 *
 * Returns a JSON string detailing the Gate (a) speed gate status and Gate (b) listening status.
 * Per Doctrine #2 and NE-005, routing remains OFF because in-register unpack overhead
 * renders Q4 slower than native Q8 on Wasm SIMD128.
 * @returns {string}
 */
export function wasm_int4_gate_status() {
    let deferred1_0;
    let deferred1_1;
    try {
        const ret = wasm.wasm_int4_gate_status();
        deferred1_0 = ret[0];
        deferred1_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
    }
}

/**
 * The body a spawned Worker runs; never returns.
 *
 * # Errors
 *
 * Throws if called before [`arm_worker_team`] published the control block, which is a host
 * sequencing bug — parking on a block that does not exist would hang silently instead.
 * @param {number} worker
 */
export function worker_loop_entry(worker) {
    const ret = wasm.worker_loop_entry(worker);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

/**
 * How many partitions the int8 team is running with; 1 means serial.
 * @returns {number}
 */
export function worker_team_width() {
    const ret = wasm.worker_team_width();
    return ret >>> 0;
}
function __wbg_get_imports(memory) {
    const import0 = {
        __proto__: null,
        __wbg_Error_208446807d0d1e30: function(arg0, arg1) {
            const ret = Error(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbg___wbindgen_boolean_get_4f1baf9a00be3c74: function(arg0) {
            const v = arg0;
            const ret = typeof(v) === 'boolean' ? v : undefined;
            return isLikeNone(ret) ? 0xFFFFFF : ret ? 1 : 0;
        },
        __wbg___wbindgen_debug_string_f249a2a76caa9a55: function(arg0, arg1) {
            const ret = debugString(arg1);
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg___wbindgen_is_function_741ff2bb612836f5: function(arg0) {
            const ret = typeof(arg0) === 'function';
            return ret;
        },
        __wbg___wbindgen_is_undefined_be5b34249ff1fc15: function(arg0) {
            const ret = arg0 === undefined;
            return ret;
        },
        __wbg___wbindgen_memory_17a1178bc3328ea3: function() {
            const ret = wasm.memory;
            return ret;
        },
        __wbg___wbindgen_rethrow_d953c34c2e20677f: function(arg0) {
            throw arg0;
        },
        __wbg___wbindgen_throw_4c88d8bf264fd984: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbg__wbg_cb_unref_09736879a3f67559: function(arg0) {
            arg0._wbg_cb_unref();
        },
        __wbg_async_d07a488424b248e8: function(arg0) {
            const ret = arg0.async;
            return ret;
        },
        __wbg_buffer_0eaa216bac6b8749: function(arg0) {
            const ret = arg0.buffer;
            return ret;
        },
        __wbg_call_40b008ba32f73991: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.call(arg1);
            return ret;
        }, arguments); },
        __wbg_call_a410eb4b59ed5965: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.call(arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_data_6d94f1893c1a6f56: function(arg0) {
            const ret = arg0.data;
            return ret;
        },
        __wbg_error_a231b77e725ef48d: function(arg0, arg1) {
            console.error(getStringFromWasm0(arg0, arg1));
        },
        __wbg_new_68957d2a912dfa0a: function(arg0) {
            const ret = new Int32Array(arg0);
            return ret;
        },
        __wbg_new_ba40181b3f24ac80: function(arg0, arg1) {
            try {
                var state0 = {a: arg0, b: arg1};
                var cb0 = (arg0, arg1) => {
                    const a = state0.a;
                    state0.a = 0;
                    try {
                        return wasm_bindgen_92e00c1c3928e405___convert__closures_____invoke___js_sys_6c1975a4848afead___Function_fn_wasm_bindgen_92e00c1c3928e405___JsValue_____wasm_bindgen_92e00c1c3928e405___sys__Undefined___js_sys_6c1975a4848afead___Function_fn_wasm_bindgen_92e00c1c3928e405___JsValue_____wasm_bindgen_92e00c1c3928e405___sys__Undefined_______true_(a, state0.b, arg0, arg1);
                    } finally {
                        state0.a = a;
                    }
                };
                const ret = new Promise(cb0);
                return ret;
            } finally {
                state0.a = 0;
            }
        },
        __wbg_new_from_slice_355c10c5d8f2addb: function(arg0, arg1) {
            const ret = new Float32Array(getArrayF32FromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_new_typed_e09da9dae6ee5935: function(arg0, arg1) {
            try {
                var state0 = {a: arg0, b: arg1};
                var cb0 = (arg0, arg1) => {
                    const a = state0.a;
                    state0.a = 0;
                    try {
                        return wasm_bindgen_92e00c1c3928e405___convert__closures_____invoke___js_sys_6c1975a4848afead___Function_fn_wasm_bindgen_92e00c1c3928e405___JsValue_____wasm_bindgen_92e00c1c3928e405___sys__Undefined___js_sys_6c1975a4848afead___Function_fn_wasm_bindgen_92e00c1c3928e405___JsValue_____wasm_bindgen_92e00c1c3928e405___sys__Undefined_______true_(a, state0.b, arg0, arg1);
                    } finally {
                        state0.a = a;
                    }
                };
                const ret = new Promise(cb0);
                return ret;
            } finally {
                state0.a = 0;
            }
        },
        __wbg_new_worker_ab40b804322ae831: function(arg0, arg1) {
            const ret = new Worker(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_now_463ac581d2fc7ea3: function() {
            const ret = Date.now();
            return ret;
        },
        __wbg_of_4cc373bef1f715a4: function(arg0, arg1, arg2) {
            const ret = Array.of(arg0, arg1, arg2);
            return ret;
        },
        __wbg_postMessage_a8a190b3536a4954: function() { return handleError(function (arg0, arg1) {
            arg0.postMessage(arg1);
        }, arguments); },
        __wbg_queueMicrotask_1e8503a8a690f0a3: function(arg0) {
            const ret = arg0.queueMicrotask;
            return ret;
        },
        __wbg_queueMicrotask_4a1a4d8dd332373b: function(arg0) {
            queueMicrotask(arg0);
        },
        __wbg_resolve_dbf78ab4942478b0: function(arg0) {
            const ret = Promise.resolve(arg0);
            return ret;
        },
        __wbg_set_onmessage_2c118f9979657ab3: function(arg0, arg1) {
            arg0.onmessage = arg1;
        },
        __wbg_static_accessor_GLOBAL_THIS_003ee833af9699fc: function() {
            const ret = typeof globalThis === 'undefined' ? undefined : globalThis;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_static_accessor_GLOBAL_e4293fb22cbe77da: function() {
            const ret = typeof global === 'undefined' ? undefined : global;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_static_accessor_SELF_53bb20457401453d: function() {
            const ret = typeof self === 'undefined' ? undefined : self;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_static_accessor_WINDOW_b5e0810bfecb7feb: function() {
            const ret = typeof window === 'undefined' ? undefined : window;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_then_3a4f899454bcf8c9: function(arg0, arg1) {
            const ret = arg0.then(arg1);
            return ret;
        },
        __wbg_then_656f253a5dd7d8ea: function(arg0, arg1, arg2) {
            const ret = arg0.then(arg1, arg2);
            return ret;
        },
        __wbg_then_e3f7f2d365708be8: function(arg0, arg1) {
            const ret = arg0.then(arg1);
            return ret;
        },
        __wbg_value_bfe4d7d3c9cebaa6: function(arg0) {
            const ret = arg0.value;
            return ret;
        },
        __wbg_waitAsync_44d21aa5306efd6b: function() {
            const ret = Atomics.waitAsync;
            return ret;
        },
        __wbg_waitAsync_8fcbe0cb448a7f98: function(arg0, arg1, arg2) {
            const ret = Atomics.waitAsync(arg0, arg1 >>> 0, arg2);
            return ret;
        },
        __wbindgen_generic_0000000000000001: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [Externref], shim_idx: 10, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_92e00c1c3928e405___convert__closures_____invoke___wasm_bindgen_92e00c1c3928e405___JsValue______true_);
            return ret;
        },
        __wbindgen_generic_0000000000000002: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [Externref], shim_idx: 73, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_92e00c1c3928e405___convert__closures_____invoke___wasm_bindgen_92e00c1c3928e405___JsValue__core_b20341d2313f0def___result__Result_____wasm_bindgen_92e00c1c3928e405___JsError___true_);
            return ret;
        },
        __wbindgen_generic_0000000000000003: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [Externref], shim_idx: 75, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_92e00c1c3928e405___convert__closures_____invoke___js_sys_6c1975a4848afead___futures__task__wait_async_polyfill__MessageEvent______true_);
            return ret;
        },
        __wbindgen_generic_0000000000000004: function(arg0) {
            // Cast intrinsic for `F64 -> Externref`.
            const ret = arg0;
            return ret;
        },
        __wbindgen_generic_0000000000000005: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            table.set(0, undefined);
            table.set(1024, undefined);
            table.set(1025, null);
            table.set(1026, true);
            table.set(1027, false);
        },
        __wbindgen_link_bdfdbb5f216b9442: function(arg0) {
            const val = `onmessage = function (ev) {
                let [ia, index, value] = ev.data;
                ia = new Int32Array(ia.buffer);
                let result = Atomics.wait(ia, index, value);
                postMessage(result);
            };
            `;
            const ret = typeof URL.createObjectURL === 'undefined' ? "data:application/javascript," + encodeURIComponent(val) : URL.createObjectURL(new Blob([val], { type: "text/javascript" }));
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        memory: memory || new WebAssembly.Memory({initial:40,maximum:65536,shared:true}),
    };
    return {
        __proto__: null,
        "./ftts_wasm_bg.js": import0,
    };
}

function wasm_bindgen_92e00c1c3928e405___convert__closures_____invoke___wasm_bindgen_92e00c1c3928e405___JsValue______true_(arg0, arg1, arg2) {
    wasm.wasm_bindgen_92e00c1c3928e405___convert__closures_____invoke___wasm_bindgen_92e00c1c3928e405___JsValue______true_(arg0, arg1, arg2);
}

function wasm_bindgen_92e00c1c3928e405___convert__closures_____invoke___js_sys_6c1975a4848afead___futures__task__wait_async_polyfill__MessageEvent______true_(arg0, arg1, arg2) {
    wasm.wasm_bindgen_92e00c1c3928e405___convert__closures_____invoke___js_sys_6c1975a4848afead___futures__task__wait_async_polyfill__MessageEvent______true_(arg0, arg1, arg2);
}

function wasm_bindgen_92e00c1c3928e405___convert__closures_____invoke___wasm_bindgen_92e00c1c3928e405___JsValue__core_b20341d2313f0def___result__Result_____wasm_bindgen_92e00c1c3928e405___JsError___true_(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_92e00c1c3928e405___convert__closures_____invoke___wasm_bindgen_92e00c1c3928e405___JsValue__core_b20341d2313f0def___result__Result_____wasm_bindgen_92e00c1c3928e405___JsError___true_(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_92e00c1c3928e405___convert__closures_____invoke___js_sys_6c1975a4848afead___Function_fn_wasm_bindgen_92e00c1c3928e405___JsValue_____wasm_bindgen_92e00c1c3928e405___sys__Undefined___js_sys_6c1975a4848afead___Function_fn_wasm_bindgen_92e00c1c3928e405___JsValue_____wasm_bindgen_92e00c1c3928e405___sys__Undefined_______true_(arg0, arg1, arg2, arg3) {
    wasm.wasm_bindgen_92e00c1c3928e405___convert__closures_____invoke___js_sys_6c1975a4848afead___Function_fn_wasm_bindgen_92e00c1c3928e405___JsValue_____wasm_bindgen_92e00c1c3928e405___sys__Undefined___js_sys_6c1975a4848afead___Function_fn_wasm_bindgen_92e00c1c3928e405___JsValue_____wasm_bindgen_92e00c1c3928e405___sys__Undefined_______true_(arg0, arg1, arg2, arg3);
}

const ModelStagingFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_modelstaging_free(ptr, 1));
const WasmEngineFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmengine_free(ptr, 1));
const WasmVoiceFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmvoice_free(ptr, 1));

function addToExternrefTable0(obj) {
    const idx = wasm.__externref_table_alloc();
    wasm.__wbindgen_externrefs.set(idx, obj);
    return idx;
}

function _assertClass(instance, klass) {
    if (!(instance instanceof klass)) {
        throw new Error(`expected instance of ${klass.name}`);
    }
}

const CLOSURE_DTORS = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(state => wasm.__wbindgen_destroy_closure(state.a, state.b));

function debugString(val) {
    switch (typeof val) {
        // primitive types
        case 'number':
        case 'boolean':
        case 'undefined':
        return `${val}`;
        case 'string':
        return JSON.stringify(val);
        case 'bigint':
        return `${val}n`;
        case 'symbol':
        return val.description !== undefined
            ? `Symbol(${val.description})`
            : 'Symbol';
        case 'function':
        return typeof val.name === 'string' && val.name !== ''
            ? `Function(${val.name})`
            : 'Function';
        case 'object': {
            if (val === null) {
                return 'null';
            }
            // objects
            if (Array.isArray(val)) {
                return '[' + Array.from(val, debugString).join(', ') + ']';
            }
            // errors
            if (val instanceof Error) {
                return `${val.name}: ${val.message}\n${val.stack}`;
            }

            const toStringOutput = toString.call(val);
            // Test for built-in
            const className = /\[object ([^\]]+)\]/.exec(toStringOutput)?.[1];

            // Failed to match the standard '[object ClassName]'
            if (className === undefined) {
                return toStringOutput;
            }
            if (className === 'Object') {
                // we're a user defined class or Object
                // JSON.stringify avoids problems with cycles, and is generally much
                // easier than looping through ownProperties of `val`.
                try {
                    return 'Object(' + JSON.stringify(val) + ')';
                } catch (_) {
                    return 'Object';
                }
            }
            // TODO we could test for more things here, like `Set`s and `Map`s.
            return className;
        }
        // Per MDN: 'This list of values is exhaustive.'
        // https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Operators/typeof#description
    }
}

function getArrayF32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayU32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

let cachedDataViewMemory0 = null;
function getDataViewMemory0() {
    if (cachedDataViewMemory0 === null || cachedDataViewMemory0.buffer !== wasm.memory.buffer) {
        cachedDataViewMemory0 = new DataView(wasm.memory.buffer);
    }
    return cachedDataViewMemory0;
}

let cachedFloat32ArrayMemory0 = null;
function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.buffer !== wasm.memory.buffer) {
        cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.buffer !== wasm.memory.buffer) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.buffer !== wasm.memory.buffer) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function handleError(f, args) {
    try {
        return f.apply(this, args);
    } catch (e) {
        const idx = addToExternrefTable0(e);
        wasm.__wbindgen_exn_store(idx);
    }
}

function isLikeNone(x) {
    return x === undefined || x === null;
}

function makeMutClosure(arg0, arg1, f) {
    const state = { a: arg0, b: arg1, cnt: 1 };
    const real = (...args) => {

        // First up with a closure we increment the internal reference
        // count. This ensures that the Rust closure environment won't
        // be deallocated while we're invoking it.
        state.cnt++;
        const a = state.a;
        state.a = 0;
        try {
            return f(a, state.b, ...args);
        } finally {
            state.a = a;
            real._wbg_cb_unref();
        }
    };
    real._wbg_cb_unref = () => {
        if (--state.cnt === 0) {
            wasm.__wbindgen_destroy_closure(state.a, state.b);
            state.a = 0;
            CLOSURE_DTORS.unregister(state);
        }
    };
    CLOSURE_DTORS.register(real, state, state);
    return real;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getFloat32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passStringToWasm0(arg, malloc, realloc) {
    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8ArrayMemory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }
    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = cachedTextEncoder.encodeInto(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = (typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8', { ignoreBOM: true }) : undefined);
if (cachedTextDecoder) cachedTextDecoder.decode();

const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(bytes) {
    numBytesDecoded += bytes.length;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
        cachedTextDecoder.decode();
        numBytesDecoded = bytes.length;
    }
    return cachedTextDecoder.decode(bytes.slice());
}

const cachedTextEncoder = (typeof TextEncoder !== 'undefined' ? new TextEncoder() : undefined);

if (cachedTextEncoder) {
    cachedTextEncoder.encodeInto = function (arg, view) {
        const buf = cachedTextEncoder.encode(arg);
        view.set(buf);
        return {
            read: arg.length,
            written: buf.length
        };
    };
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module, thread_stack_size) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedDataViewMemory0 = null;
    cachedFloat32ArrayMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    if (typeof thread_stack_size !== 'undefined' && (typeof thread_stack_size !== 'number' || thread_stack_size === 0 || thread_stack_size % 65536 !== 0)) {
        throw new Error('invalid stack size');
    }

    wasm.__wbindgen_start(thread_stack_size);
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module, memory) {
    if (wasm !== undefined) return wasm;

    let thread_stack_size
    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module, memory, thread_stack_size} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports(memory);
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module, thread_stack_size);
}

let __wbg_init_promise;
async function __wbg_init(module_or_path, memory) {
    if (wasm !== undefined) return wasm;
    if (__wbg_init_promise === undefined) {
        __wbg_init_promise = __wbg_init_once(module_or_path, memory);
        __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
    }
    return __wbg_init_promise;
}

async function __wbg_init_once(module_or_path, memory) {
    let thread_stack_size
    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path, memory, thread_stack_size} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('ftts_wasm_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports(memory);

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module, thread_stack_size);
}

export { initSync, __wbg_init as default };

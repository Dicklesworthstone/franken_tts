/* franken_tts C ABI — the native engine behind the iOS app.
 *
 * Contract (mirrored in crates/ftts-ffi/src/lib.rs, which is the source of truth):
 *   - int-returning functions use 0 for success; on failure,
 *     ftts_last_error_message() describes the problem (thread-local, valid until the
 *     next failing call on the same thread; never NULL, empty before any failure).
 *   - FttsEngine is NOT thread-safe: the caller serializes all access to one handle.
 *   - Strings are NUL-terminated UTF-8 unless a byte length is explicitly supplied.
 *   - PCM from ftts_synthesize is mono f32 at 24 kHz, owned by the caller, released
 *     with ftts_pcm_free using the exact returned length.
 */
#ifndef FTTS_FFI_H
#define FTTS_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Floats in a speaker x-vector (every preset and enroll output). */
#define FTTS_SPEAKER_WIDTH 1024

typedef struct FttsEngine FttsEngine;
typedef struct FttsVoice FttsVoice;
typedef struct FttsCancellation FttsCancellation;
typedef struct FttsTextFeed FttsTextFeed;

/* Versioned, privacy-safe lifecycle telemetry. No event contains text, voice data,
 * token ids, audio samples, or other user content. `current` is always measured;
 * `total` is zero when unknown. FTTS_PROGRESS_FLAG_TOTAL_IS_UPPER_BOUND marks a
 * predicted ceiling rather than an exact terminal total. */
#define FTTS_PROGRESS_ABI_VERSION 1
#define FTTS_PROGRESS_FLAG_TOTAL_IS_UPPER_BOUND 1
#define FTTS_PROGRESS_FLAG_INVALIDATES_OUTPUT 2

#define FTTS_PROGRESS_KIND_STAGE_STARTED 1
#define FTTS_PROGRESS_KIND_STAGE_FINISHED 2
#define FTTS_PROGRESS_KIND_UNIT 3
#define FTTS_PROGRESS_KIND_ADMISSION 4
#define FTTS_PROGRESS_KIND_HEALTH 5

#define FTTS_PROGRESS_STAGE_MODEL_BUNDLE 1
#define FTTS_PROGRESS_STAGE_MODEL_WEIGHTS 2
#define FTTS_PROGRESS_STAGE_RUNTIME 3
#define FTTS_PROGRESS_STAGE_SYNTHESIS 4
#define FTTS_PROGRESS_STAGE_TEXT 5
#define FTTS_PROGRESS_STAGE_FRAMES 6
#define FTTS_PROGRESS_STAGE_CODEC 7
#define FTTS_PROGRESS_STAGE_RESOURCE_ADMISSION 8
#define FTTS_PROGRESS_STAGE_HEALTH 9

typedef struct FttsProgressEvent {
    uint32_t abi_version;
    uint32_t kind;
    uint32_t stage;
    uint32_t flags;
    uint64_t current;
    uint64_t total;
    uint64_t detail;
    double elapsed_ms;
} FttsProgressEvent;

/* Called synchronously on whichever engine thread emitted the event. Return promptly.
 * Returning nonzero requests cooperative cancellation. The event pointer is valid only
 * for the duration of the callback. The callback must not call back into the same engine
 * and must not throw/unwind. A NULL callback disables progress delivery. */
typedef int32_t (*FttsProgressFn)(void *ctx, const FttsProgressEvent *event);

/* Last failure on this thread, as UTF-8. Never NULL. */
const char *ftts_last_error_message(void);

/* Static JSON array of {name, character} for the built-in voices. */
const char *ftts_presets_json(void);

/* Copies the named preset's x-vector into out[FTTS_SPEAKER_WIDTH]. 0 on success. */
int32_t ftts_preset_vector(const char *name, float *out);

/* Opens the engine over a complete model directory. NULL on failure. */
FttsEngine *ftts_engine_open(const char *model_dir);

/* As above, with truthful coarse load-stage events. Callbacks run on the calling
 * thread and may cancel between bundle resolution, hydration, and runtime creation. */
FttsEngine *ftts_engine_open_with_progress(const char *model_dir,
                                           FttsProgressFn on_progress, void *ctx);

/* As above, with an optional caller-owned cancellation handle. Another thread may
 * request cancellation during artifact verification or model hydration; workers
 * observe the token without invoking progress callbacks. A pre-cancelled handle
 * refuses before reading a non-NULL model_dir. Keep the handle and callback context
 * alive until this call returns. NULL on failure/observed cancellation, with no
 * engine or partial model published. A successful handle is caller-owned even if
 * cancellation races the final return. NULL handle retains callback-only cancellation. */
FttsEngine *ftts_engine_open_with_cancellation(
    const char *model_dir, FttsProgressFn on_progress, void *ctx,
    const FttsCancellation *handle);

/* Releases an engine. NULL is a no-op. */
void ftts_engine_close(FttsEngine *engine);

/* Portable voices: validated .ftvoice packs or raw 4096-byte little-endian .spk
 * vectors. Imports do not require an engine/model. QUALITY packs retain transcript,
 * codec tokens, and embedding; corrupt packs fail rather than degrading to quick voices.
 * A handle owns copied conditioning and is immutable. Concurrent reads (including
 * synthesis on independent, externally serialized engines) are allowed. Keep the
 * handle alive until every call borrowing it returns, then close it exactly once.
 * Hosts retain the original artifact if they need its provenance/consent metadata. */
#define FTTS_MAX_VOICE_FILE_BYTES (64 * 1024 * 1024)
FttsVoice *ftts_voice_open(const char *path);
/* Same parser, limited to FTTS_MAX_VOICE_FILE_BYTES. bytes must be readable for len
 * bytes during this call only; it may be released or modified after return.
 * NULL signals failure for either constructor; see ftts_last_error_message(). */
FttsVoice *ftts_voice_from_bytes(const uint8_t *bytes, size_t len);
void ftts_voice_close(FttsVoice *voice); /* NULL is a no-op. */
/* 1 = transcript-backed ICL, 0 = embedding-only, -1 = invalid handle. */
int32_t ftts_voice_is_icl(const FttsVoice *voice);
/* Copies the original embedding to out[FTTS_SPEAKER_WIDTH]; 0 on success. */
int32_t ftts_voice_vector(const FttsVoice *voice, float *out);

/* Selects the target language for ALL subsequent synthesis calls on this handle,
 * including progress, streaming, and multi-voice comparison. New engines default
 * to English. Enrollment/reference metadata is unaffected. The caller serializes
 * this setter with synthesis and must not call it from an engine callback.
 *
 * Accepts auto, chinese/zh, english/en, german/de, italian/it, portuguese/pt,
 * spanish/es, japanese/ja, korean/ko, french/fr, russian/ru (case-insensitive).
 * auto asks the model to infer the language. Unsupported names, invalid UTF-8,
 * and NULL pointers fail; failure preserves the previous language. */
int32_t ftts_engine_set_language(FttsEngine *engine, const char *language);

/* Synthesizes text with the given speaker vector (must be FTTS_SPEAKER_WIDTH floats).
 * On end-of-speech writes a caller-owned buffer to *out_pcm / *out_len. If a generation
 * limit cuts the utterance short, returns failure with NULL / 0 outputs. */
int32_t ftts_synthesize(FttsEngine *engine, const char *text, const float *speaker,
                        size_t speaker_len, uint64_t seed, float **out_pcm,
                        size_t *out_len);

/* As above, with the engine's real privacy-safe observer events. Frame `current` is
 * exact; its `total` is a predicted maximum and carries TOTAL_IS_UPPER_BOUND. Codec
 * units are actual decoded frame/sample counts. A callback-requested cancellation
 * returns FTTS_SYNTH_CANCELLED and does not publish PCM. */
int32_t ftts_synthesize_with_progress(FttsEngine *engine, const char *text,
                                      const float *speaker, size_t speaker_len,
                                      uint64_t seed, FttsProgressFn on_progress,
                                      void *ctx, float **out_pcm, size_t *out_len);

/* Full portable-voice synthesis. Uses the same progress, completion, cancellation,
 * profile, and PCM-ownership contract as ftts_synthesize_with_progress.
 * The voice stays alive until return. A NULL progress callback is allowed.
 * Valid output slots are cleared to NULL / 0 before any input validation failure. */
int32_t ftts_synthesize_voice_with_progress(
    FttsEngine *engine, const char *text, const FttsVoice *voice, uint64_t seed,
    FttsProgressFn on_progress, void *ctx, float **out_pcm, size_t *out_len);

/* Multi-voice comparison: tokenization and sparse cold text-row preparation happen
 * once, then every x-vector runs through its own real speaker-conditioned prefill,
 * autoregressive generation, and codec decode. Voices are serial to bound phone memory.
 *
 * `speakers` is a flat voice_count * FTTS_SPEAKER_WIDTH matrix. Progress identifies
 * the zero-based voice index. `on_voice` receives borrowed mono 24 kHz f32 PCM and
 * profile JSON valid only during that callback; copy anything retained. Returning
 * nonzero from either callback cooperatively cancels the batch before another voice.
 * A generation limit stops the batch with an error before on_voice for the truncated take.
 * Previously delivered voices remain valid under the callback ownership contract.
 * Callbacks may run on engine threads, must return promptly, must not unwind, and must
 * not call back into the same engine. `on_voice` is required; progress may be NULL. */
typedef int32_t (*FttsVoiceProgressFn)(void *ctx, size_t voice_index,
                                       const FttsProgressEvent *event);
typedef int32_t (*FttsVoiceResultFn)(void *ctx, size_t voice_index,
                                     const float *pcm, size_t len,
                                     const char *profile_json);
int32_t ftts_synthesize_many_with_progress(
    FttsEngine *engine, const char *text, const float *speakers,
    size_t speaker_len, size_t voice_count, uint64_t seed,
    FttsVoiceProgressFn on_progress, FttsVoiceResultFn on_voice, void *ctx);

/* Explicit shared-cohort comparison. The serial entrypoint above remains the
 * lowest-memory default. Choose batch_size 1–6; voice_count must be 1–64 and
 * speaker_len must equal voice_count * FTTS_SPEAKER_WIDTH.
 *
 * Shared generator/codec operations retain separate causal histories and samplers.
 * One failed/truncated/empty voice does not discard healthy peers. Every settled
 * row reaches exactly one of on_voice/on_failure with its original index, in input
 * order within its cohort. Both callbacks are required; progress may be NULL.
 * A global validation/admission failure can return before all rows settle.
 *
 * Returns 0 only when every voice completed, 1 after any failure (with a summary
 * from ftts_last_error_message), or FTTS_SYNTH_CANCELLED. A nonzero callback verdict
 * cancels all remaining work/delivery. An optional live cancellation handle also
 * works before the first packet. Keep it alive until return.
 *
 * PCM is unchanged mono 24 kHz f32. One cohort divides a 128 MiB sample-payload
 * budget equally among its voices; a voice exceeding its share fails without
 * publishing a partial take. Allocator overhead is excluded. Model/KV admission
 * is separate; this is not a process-RSS cap.
 * Progress reports actual codec packets with total=0 when unknown. Per-row profile
 * JSON has event="voice_cohort_profile", scope="shared_cohort", cohort_wall_ms,
 * cohort_first_voice, cohort_voice_count, frames, and sample_count. It deliberately
 * has no singleton stage timings; shared wall time must not be summed over voices.
 * No speed improvement is implied by selecting a larger cohort.
 *
 * All callbacks obey the same prompt-return, lifetime and non-reentrancy rules
 * above. Failure messages are borrowed UTF-8 strings valid only in the callback. */
#define FTTS_MAX_VOICE_BATCH_SIZE 6
#define FTTS_MAX_COMPARISON_VOICES 64
#define FTTS_VOICE_BATCH_PCM_BYTES (128u * 1024u * 1024u)
typedef int32_t (*FttsVoiceFailureFn)(void *ctx, size_t voice_index,
                                      const char *message);
int32_t ftts_synthesize_many_batched_with_progress(
    FttsEngine *engine, const char *text, const float *speakers,
    size_t speaker_len, size_t voice_count, uint64_t seed, size_t batch_size,
    FttsVoiceProgressFn on_progress, FttsVoiceResultFn on_voice,
    FttsVoiceFailureFn on_failure, void *ctx, const FttsCancellation *handle);

/* Portable-voice comparison with the same cohort limits, callbacks, cancellation,
 * retained-PCM budget and result semantics as the x-vector batch function above.
 * Each entry may be QUICK or QUALITY; QUALITY keeps its own transcript and codec
 * reference and is never reduced to its embedding. Engine admission reserves all
 * valid rows in each cohort together before preparing their model state.
 *
 * `voices` contains voice_count initialized pointers to live immutable FttsVoice
 * handles. Repeated handles are allowed. The caller retains the pointer array and
 * every handle, unchanged, until return; callbacks must not close any borrowed
 * voice. No ownership is transferred. NULL arrays/entries are global validation
 * errors before engine work. Valid handles whose conditioning cannot be prepared
 * or synthesized fail through on_failure with their original zero-based index;
 * healthy voices remain deliverable. Text, seed and engine language are shared.
 * Copy any PCM, profile JSON or error message retained after its callback. */
int32_t ftts_synthesize_voices_batched_with_progress(
    FttsEngine *engine, const char *text, const FttsVoice *const *voices,
    size_t voice_count, uint64_t seed, size_t batch_size,
    FttsVoiceProgressFn on_progress, FttsVoiceResultFn on_voice,
    FttsVoiceFailureFn on_failure, void *ctx, const FttsCancellation *handle);

/* JSON attribution for the most recent successful synthesis. The pointer remains valid
 * until the next successful synthesis or engine close. Durations are milliseconds;
 * codec_active_ms overlaps generation_ms because codec decode runs concurrently.
 * Batched comparison instead publishes the shared-cohort schema documented above. */
const char *ftts_last_synthesis_profile_json(const FttsEngine *engine);

/* Releases a buffer from ftts_synthesize. len must be the returned length. */
void ftts_pcm_free(float *pcm, size_t len);

/* Streaming synthesis: `on_packet` receives each decoded packet the moment it exists,
 * ON THE ENGINE'S DECODE THREAD — return promptly, hand samples to your audio queue,
 * and do not call back into this engine from inside it. `samples` are mono 24 kHz f32
 * in [-1, 1] (f32 end to end: AVAudioEngine plays Float32 natively), valid only for
 * the duration of the call — copy them out. `frame_index` counts 80 ms frames already
 * delivered before this packet. `packet_frames` picks the cadence (1 = lowest first-
 * audio latency, 4 = the whole-buffer call's historical cadence). Returning nonzero
 * from `on_packet` requests cancellation: delivery stops within one packet and the
 * call returns FTTS_SYNTH_CANCELLED. The callback must not throw/unwind (C contract).
 * `on_packet` is required; a NULL callback is rejected without reading other inputs.
 * Returns 0 on success, FTTS_SYNTH_CANCELLED (6) when the callback cancelled,
 * any other nonzero on failure (see ftts_last_error_message). A generation limit
 * reports failure after delivery of the available partial packets. The engine handle
 * stays externally serialized, exactly as for ftts_synthesize. */
#define FTTS_SYNTH_CANCELLED 6
typedef int32_t (*FttsPacketFn)(void *ctx, const float *samples, size_t len,
                                uint64_t frame_index);
int32_t ftts_synthesize_streaming(FttsEngine *engine, const char *text,
                                  const float *speaker, size_t speaker_len,
                                  uint64_t seed, size_t packet_frames,
                                  FttsPacketFn on_packet, void *ctx);

/* Optional out-of-band cancellation for model loading, synthesis, or enrollment.
 * Allocate one handle per call. A request is sticky and safe from any thread,
 * including before the operation starts. It uses cooperative checkpoints
 * independently of progress events and PCM packet cadence. A callback already in
 * flight can complete. Keep the handle and callback context alive until the
 * operation returns; free only after all calls referencing it have returned.
 * NULL selects callback-only cancellation on APIs that support a callback. */
FttsCancellation *ftts_cancellation_new(void);
void ftts_cancellation_request(const FttsCancellation *handle);
void ftts_cancellation_free(FttsCancellation *handle);
int32_t ftts_synthesize_streaming_with_cancellation(
    FttsEngine *engine, const char *text, const float *speaker, size_t speaker_len,
    uint64_t seed, size_t packet_frames, FttsPacketFn on_packet, void *ctx,
    const FttsCancellation *handle);

/* Full portable-voice streaming. Packet delivery, cancellation, end-of-speech
 * requirements, and callback ownership match the streaming API above. The voice
 * and optional cancellation handle must stay alive until this call returns.
 * on_packet is required and is checked before any input pointer is read. */
int32_t ftts_synthesize_voice_streaming(
    FttsEngine *engine, const char *text, const FttsVoice *voice, uint64_t seed,
    size_t packet_frames, FttsPacketFn on_packet, void *ctx,
    const FttsCancellation *handle);

/* Incremental UTF-8 input for exactly ONE utterance. This handle is independent of
 * the engine: producer threads may append/finish/cancel while the engine owner is
 * inside either blocking text-stream synthesis function below. Those operations
 * are thread-safe and ordered by acceptance. The feed owns no model or voice.
 *
 * max_bytes is 1..65536 and max_parts is 1..256. append copies the whole fragment
 * or accepts nothing; it NEVER waits for space or a busy inbox lock. Return 0 means
 * accepted, FTTS_TEXT_FEED_FULL means retry the exact fragment, 6 means cancelled,
 * and other nonzero means invalid input/closed (see the thread-local last error).
 * bytes need not be NUL-terminated, but must be valid complete UTF-8 with no NUL.
 * NULL bytes is allowed only with len == 0. Empty appends consume no queue slot.
 * finish succeeds exactly once and needs no free inbox slot; all earlier accepted
 * fragments precede it. Later appends/finishes fail. Cancel is sticky and may be
 * requested before synthesis. A feed cannot be reused, even after failure.
 *
 * The consumer withholds incomplete words, whitespace runs and Unicode sequences
 * using the loaded tokenizer's default NFC policy; append boundaries add no spaces.
 * Its uncommitted suffix is separately bounded to 65536 bytes. Oversized accumulated
 * input or model admission refusal fails synthesis explicitly. Complete clauses
 * keep latency and retained text small. Before admission, 60 s without new input
 * fails; active continuation stalls use the engine's existing timeout. An unfinished or
 * prematurely terminated text stream is an error, never a successful truncation.
 *
 * Free only after ALL calls borrowing the feed have returned. Free does not finish
 * or cancel an active call. A rejected second consumer does not disturb the first. */
#define FTTS_TEXT_FEED_FULL 2
#define FTTS_TEXT_FEED_MAX_BYTES 65536
#define FTTS_TEXT_FEED_MAX_PARTS 256
FttsTextFeed *ftts_text_feed_new(size_t max_bytes, size_t max_parts);
int32_t ftts_text_feed_append(const FttsTextFeed *feed,
                             const uint8_t *bytes, size_t len);
int32_t ftts_text_feed_finish(const FttsTextFeed *feed);
void ftts_text_feed_cancel(const FttsTextFeed *feed);
void ftts_text_feed_free(FttsTextFeed *feed);

/* Blocking live text-to-PCM. Keep the engine, feed, speaker/voice, callback and ctx
 * alive throughout the call; serialize engine access. packet_frames is 1..1024.
 * on_packet uses the same sample ownership and cumulative frame_index contract as
 * above, but runs ON THIS CALLING THREAD. It may append/finish/cancel its feed, but
 * must not reenter the engine or throw/unwind. A blocking playback sink must provide
 * its own cancellation wakeup. Cancellation is cooperative between live-session
 * work quanta and codec checkpoints; it cannot forcibly interrupt a callback.
 * Return 0 requires end of speech, all accepted input submitted to the model, and
 * input finished. Natural model EOS does not certify that every word was spoken.
 * Return 6 means feed/callback cancellation; other nonzero means failure with possible
 * partial PCM already delivered. Full voices retain ICL conditioning; a short
 * reference-aligned prefix waits for more text or finish. Successful calls publish
 * last-profile JSON {mode:"live_text",total_ms,frames,samples}; phase timings are
 * unavailable on this route. */
int32_t ftts_synthesize_text_stream(
    FttsEngine *engine, const FttsTextFeed *feed,
    const float *speaker, size_t speaker_len, uint64_t seed, size_t packet_frames,
    FttsPacketFn on_packet, void *ctx);
int32_t ftts_synthesize_voice_text_stream(
    FttsEngine *engine, const FttsTextFeed *feed, const FttsVoice *voice,
    uint64_t seed, size_t packet_frames, FttsPacketFn on_packet, void *ctx);

/* Selects a reference for transcript-free enrollment using the same signal ranking
 * as ftts enroll --select-segment. Pass raw mono 24 kHz PCM before any cleanup.
 * On success, [out_start, out_end) is the selected interval in samples. The
 * selector prefers six seconds, can salvage a three-second excerpt, and retains
 * the whole take when appropriate. Both output slots must be writable, distinct
 * and disjoint from pcm. No model is required.
 * Returns 0 on success. On error, discard the outputs and read the last error. */
int32_t ftts_select_reference_segment(const float *pcm, size_t len,
                                      size_t *out_start, size_t *out_end);

/* Enrolls a voice from finite mono 24 kHz f32 PCM into out[FTTS_SPEAKER_WIDTH].
 * Accepts 385..1440000 samples (up to 60 seconds), checked before copying,
 * cleanup or model work. Select an excerpt from longer recordings first.
 * Returns 0 on success. On failure out is unchanged. */
int32_t ftts_enroll(FttsEngine *engine, const float *pcm, size_t len, float *out);

/* Same QUICK enrollment and output contract, with optional cooperative cancellation.
 * A non-NULL handle may be signalled from any thread and stays live through return.
 * Cancellation is checked before reading PCM, between cleanup/feature/encoder stages,
 * and before publishing out. A running cleanup operation or kernel finishes first.
 * Returns FTTS_SYNTH_CANCELLED when cancelled, with out unchanged. Keep engine access
 * serialized until this call returns, including after requesting cancellation. */
int32_t ftts_enroll_with_cancellation(FttsEngine *engine, const float *pcm, size_t len,
                                    float *out, const FttsCancellation *handle);

/* Enroll a reusable QUICK voice and its original private .ftvoice together.
 * The finite mono 24 kHz input has the same 385..1440000-sample bounds as ftts_enroll.
 * consent_attested is the host's interactive confirmation: 1 records permission
 * to clone this voice, 0 records no affirmation; other values are rejected.
 * The recipe retains the embedding, consent, engine identity, source sample count
 * and SHA-256 of the supplied little-endian f32 PCM BEFORE native cleanup. This is
 * a PCM identity, not the hash of an original WAV container. No audio is embedded.
 *
 * Success publishes an owned FttsVoice and an independently owned artifact buffer.
 * Close the voice with ftts_voice_close and free the bytes with ftts_voice_bytes_free.
 * Keep these original bytes for saving/export; imported legacy vectors are never
 * upgraded or assigned new consent. All three output slots must be writable and
 * disjoint from inputs/each other; on failure valid slots are cleared to NULL/0.
 * A non-NULL cancellation handle remains live through return. Cancellation returns
 * FTTS_SYNTH_CANCELLED without publishing either result. Engine access stays serialized. */
int32_t ftts_enroll_quick_voice(FttsEngine *engine, const float *pcm, size_t len,
                                int32_t consent_attested, const FttsCancellation *handle,
                                FttsVoice **out_voice, uint8_t **out_bytes, size_t *out_len);

/* Enroll an ICL voice from one caller-selected mono 24 kHz reference (up to
 * 30 seconds) and its verbatim transcript. transcript_len is the exact UTF-8 byte
 * length, 1..65536, excluding any terminator. Both inputs remain readable through
 * return. The host obtains consent and checks the words against this clip.
 * Enrollment applies the native cleanup policy, screens voiced duration and text,
 * and extracts the embedding and codec tokens from the same cleaned samples.
 * Requires speech encoder weights. Missing weights or rejected text are errors.
 *
 * Returns 0 and one owned FttsVoice on success. Use it with the portable-voice
 * synthesis APIs and release it with ftts_voice_close. On failure a valid output
 * slot is cleared to NULL. A non-NULL cancellation handle may be signalled from
 * any thread and must remain live through return; cancellation returns
 * FTTS_SYNTH_CANCELLED. Engine access stays externally serialized. */
int32_t ftts_enroll_icl_voice(FttsEngine *engine, const float *pcm, size_t len,
                              const uint8_t *transcript, size_t transcript_len,
                              const FttsCancellation *handle, FttsVoice **out_voice);

/* Serialize a voice created by ftts_enroll_icl_voice as a durable private .ftvoice.
 * The artifact contains transcript, codec tokens, embedding and input sample count.
 * It contains no reference recording. consent_attested is an explicit host flag:
 * 1 records an affirmation of the right to clone this voice, 0 records no affirmation.
 * To save or redistribute an imported voice, keep its original artifact. This API
 * refuses to assign a new consent record to an imported voice.
 * Both output slots are writable and disjoint. Success transfers one buffer to the
 * caller; release it once with the exact length. Failure clears valid output slots. */
int32_t ftts_voice_export_enrolled_private(const FttsVoice *voice, int32_t consent_attested,
                                           uint8_t **out_bytes, size_t *out_len);
/* Export an existing .ftvoice under a privacy profile without loading a model.
 * PRIVATE keeps the embedding, available ICL transcript and codec tokens, and
 * metadata. MINIMAL keeps embeddings, consent and provenance. Both remove
 * recordings from every retained member. The original file is never modified.
 * input must be readable for len bytes (1..64 MiB). Output slots must be
 * writable and disjoint from input and each other. On error, valid slots are
 * NULL/0. Free the successful buffer once with ftts_voice_bytes_free. */
#define FTTS_VOICE_PROFILE_PRIVATE 1
#define FTTS_VOICE_PROFILE_MINIMAL 2
int32_t ftts_voice_export_profile(const uint8_t *input, size_t len, int32_t profile,
                                  uint8_t **out_bytes, size_t *out_len);

void ftts_voice_bytes_free(uint8_t *bytes, size_t len);

/* ---- branded share video: identical frames to `ftts make-video` -------------------- */

/* 1 when the neural denoiser artifact is in the engine's model directory. */
int32_t ftts_denoise_available(const FttsEngine *engine);

/* Denoises finite, nonempty mono 24 kHz f32 PCM, including synthesized output.
 * Enrollment's duration limits do not apply. len * sizeof(float) must fit in
 * PTRDIFF_MAX; length and finiteness are checked before model work.
 * Writes an owned buffer of the SAME length to out_pcm
 * (release with ftts_pcm_free). 0 on success; nonzero when the denoiser is absent or
 * fails — the caller keeps its original audio and out_pcm is cleared to NULL. */
int32_t ftts_denoise(const FttsEngine *engine, const float *pcm, size_t len,
                     float **out_pcm);

typedef struct FttsVideoRenderer FttsVideoRenderer;

uint32_t ftts_video_width(void);
uint32_t ftts_video_height(void);
uint32_t ftts_video_fps(void);

/* Opens a renderer over finished speech PCM. NULL on failure. */
FttsVideoRenderer *ftts_video_open(const float *pcm, size_t len, uint32_t sample_rate,
                                   const char *voice_label);
/* Open a renderer without retaining audio. The caller supplies the exact mono
 * PCM window for each rendered frame. Either constructor uses ftts_video_close.
 * Queries and frame renders may run concurrently; serialize them against close. */
FttsVideoRenderer *ftts_video_open_windowed(size_t sample_count, uint32_t sample_rate,
                                            const char *voice_label);
/* Return the absolute sample offset and count (including interpolation lookahead).
 * The two output pointers must be distinct. Returns 0 on success. */
int32_t ftts_video_frame_window(const FttsVideoRenderer *renderer, size_t frame,
                                size_t *offset, size_t *count);
/* Borrow the samples from the queried range for this call only. len must equal
 * count; pcm may be NULL when count == 0. out is disjoint from pcm and must
 * hold stride * height bytes, stride >= width * 4. Returns 0 on success. */
int32_t ftts_video_render_window_bgra(const FttsVideoRenderer *renderer, size_t frame,
                                      const float *pcm, size_t len, uint8_t *out, size_t stride);
size_t ftts_video_frame_count(const FttsVideoRenderer *renderer);
/* Renders RGB24 into out (width*height*3 bytes). 0 on success. Frames are pure
 * functions of immutable renderer state, so concurrent calls over ONE renderer are
 * allowed (open/close still serialized against renders). */
int32_t ftts_video_render_frame(const FttsVideoRenderer *renderer, size_t frame,
                                uint8_t *out);
/* As above, but BGRA32 with a caller-chosen row stride in bytes (CoreVideo's
 * layout). out must hold stride * height bytes; stride >= width * 4. */
int32_t ftts_video_render_frame_bgra(const FttsVideoRenderer *renderer, size_t frame,
                                     uint8_t *out, size_t stride);
void ftts_video_close(FttsVideoRenderer *renderer);

#ifdef __cplusplus
}
#endif

#endif /* FTTS_FFI_H */

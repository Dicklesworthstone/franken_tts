# franken_tts

![franken_tts](assets/frankentts_illustration.webp)

**A pure-Rust, memory-safe, CPU-only runtime for one text-to-speech model: [Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base). Zero-shot voice cloning with no Python, no ML framework, and no GPU at inference.**

[![License: MIT + rider](https://img.shields.io/badge/license-MIT%20%2B%20rider-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-nightly-orange.svg)](https://www.rust-lang.org/)
[![Version](https://img.shields.io/badge/version-0.1.12-green.svg)](https://github.com/Dicklesworthstone/franken_tts/releases)

```bash
# macOS / Linux
curl -fsSL https://raw.githubusercontent.com/Dicklesworthstone/franken_tts/main/install.sh | bash

# macOS / Linux, via Homebrew
brew install dicklesworthstone/tap/franken-tts
```

```powershell
# Windows
& ([scriptblock]::Create((irm "https://raw.githubusercontent.com/Dicklesworthstone/franken_tts/main/install.ps1"))) -EasyMode
```

Sibling of [franken_ocr](https://github.com/Dicklesworthstone/franken_ocr) and franken_whisper: one fixed model revision, model-specific kernels, and no pretense of being a general speech framework.

---

## TL;DR

**The problem.** Running a modern voice-cloning TTS model normally means dragging in Python, PyTorch, and a GPU for a 0.6B-parameter model. And Qwen3-TTS's public story of "a 12.5 Hz model" hides its real CPU cost: a **15-step autoregressive residual-code microdecoder inside every 80 ms frame**. The 28-layer talker runs once, then a 5-layer code predictor runs *fifteen sequential times* (per-depth embeddings, per-depth 2,048-way heads), then a causal codec decodes. First-order Q8 weight traffic is ≈1.65 GB per frame; the microdecoder body accounts for ~1.18 GB of it, reread 15×.

**The solution.** `franken_tts` reimplements the whole pipeline in safe Rust, verified seam-by-seam against the upstream PyTorch model, and treats that hidden microdecoder as the primary optimization target rather than a liability: cache-resident hot-packing, per-depth quantization, and **FrankenMTP**, speculative block drafting that the 5-layer predictor itself verifies exactly in a single causal pass. Per-depth quantization ships today as the default int8 route. The other two are still ahead: the cache-resident hot pack is designed but unimplemented, and FrankenMTP's drafter and block-verification primitives exist in-tree without being wired into the generation path. The bit-exact f32 reference engine stays one environment variable away.

| Why franken_tts | |
|---|---|
| **Faster than real time on CPU** | Speech synthesizes faster than it plays on a Mac Mini M4 Pro — no GPU, and the biggest optimization is still ahead. |
| **One binary, no runtime deps** | `ftts say "text" --voice v.spk -o out.wav`. No Python, no PyTorch, no CUDA. |
| **Memory-safe** | Pure Rust, end to end. |
| **Verified against the oracle** | Argmax-exact talker parity vs oracle through all 28 layers; whole-utterance codec codes exact vs oracle; audio envelope checked against the pinned PyTorch reference. |
| **Deterministic streaming** | Codec streaming output is bit-identical to offline decoding under every packet schedule. |
| **Agent-first** | `ftts robot schema` emits NDJSON events with stable exit codes. |

## Quick example

Three commands, no configuration:

```bash
ftts pull                              # one-time: fetch the quantized model (~2.0 GB, SHA-256 verified)
ftts say "Now is the time for all good men to come to the aid of the agents" out.m4a
```

That speaks immediately with **matt**, the built-in default voice. Eighteen built-ins ship in the binary — `matt` (the default), `james`, `leo`, `robert`, `liam`, `anthony`, `russell`, `steve`, `daniel`, `laurence`, `jack`, `michael`, and `denzel` (masculine), plus `judy`, `aria`, `ember`, `meryl`, and `jodie` (feminine) — selectable by name with `--voice`:

```bash
ftts say --voice james "Uh, excuse me, I was here first." test.m4a && afplay test.m4a
ftts say --voice judy  "Same sentence, different voice."   judy.m4a && afplay judy.m4a
```

Note that `--voice` is an option of `ftts say` (two dashes, before the text), not of your audio player. Clone your own voice from any recording you have the right to use, and it becomes the default:

```bash
ftts enroll voice_memo.m4a --default   # your voice replaces the built-in default
ftts say "Hello in my own voice" hello.m4a
ftts say --voice matt "And back to a built-in one" matt.m4a
```

`ftts voices` lists the built-ins with a one-line character each (one NDJSON `preset_voices` event when piped), and `ftts voices --preview aria` renders the fixed preview sentence in a voice — the same sentence the playground's ▶ controls play, so a voice sounds the same on both — to `ftts-preview-aria.wav` (or `-o` any `say` output format). The built-ins are ordinary enrolled x-vectors, each approved by listening before it shipped. The model installs into `~/.cache/franken_tts/model` and every command finds it there automatically; `--model` and `FTTS_MODEL_DIR` remain available to point elsewhere.

The output format follows the extension. `.wav` comes straight from the built-in pure-Rust encoder; `.ulaw` and `.mulaw` produce native, headerless 8 kHz G.711 mu-law for phone systems. `.m4a`, `.mp3`, and `.flac` are converted from WAV by whichever system encoder is present (`afconvert` on macOS, `ffmpeg`, `lame`, `flac`), and if none is found you get an error naming the tools rather than a silently different format. Generation stops at the model's EOS, with a text-proportional frame cap as a backstop; set `FTTS_MAX_FRAMES` only when you want an exact cap. `--model`, `--voice`, and `-o` remain available for explicit control.

### Share videos: `ftts make-video`

One command turns a sentence into a share-ready 1080p video — the FrankenTTS artwork with a slow Ken Burns drift, a live waveform of the speech, and the voice's name on a pill:

```bash
ftts make-video "FrankenTTS renders its own share videos now." demo.mp4 --voice aria
ftts make-video --audio existing.wav --label "My Voice" clip.mp4   # render audio you already have
```

Every frame is drawn by memory-safe Rust inside the binary — the embedded illustration (QOI), the waveform, and the text (IBM Plex via `fmd-font`, rasterized in-process). Only the final H.264+AAC encode uses a system encoder, under the same contract as `.m4a` output: `.mp4` needs `ffmpeg`, while a `.y4m` output path renders natively with a `.wav` beside it and needs no encoder at all. Custom voices work exactly as in `say`, so a clip of your own cloned voice carries the project's look when you share it.

### Voice cards: `ftts card`

A voice card is a picture that carries the voice itself. The green mosaic in the image IS the 1,024-float speaker embedding, written at two bits per cell across a 144×144 grid with QR-style finder patterns and interleaved Reed-Solomon error correction, so the card survives screenshots and messaging-app recompression; a lossless PNG chunk in the same file is used first when the bytes arrive intact. The format is shared with the iOS app — a card exported here imports on a phone from Photos, and a card shared from a phone imports here:

```bash
ftts card export aria -o aria-card.png          # any preset, or a .spk file
ftts card export my_voice.spk --name "Jeff"     # name is written into the card
ftts card import aria-card.png                  # writes aria.spk next to the image
ftts say "Hello from a picture." --voice aria-card.png   # or skip the import entirely
```

The two encoders are bit-identical by pinned test (`crates/ftts-voicecard`), and import decodes PNG and JPEG. Cards hold only the small voiceprint, never a recording; share only voices that are yours to share.

### Warm starts: the resident engine

The first `ftts say` of a session pays the model load; when it finishes, the loaded model stays behind in a small helper process, and the next `say` starts synthesizing at once instead of spending seconds reloading weights. The helper is spawned from the same binary, listens only on a loopback port recorded in a file that only your user can read, keeps no record of what it spoke, and exits on its own after ten minutes without a request (`FTTS_RESIDENT_IDLE_SECS` adjusts the window). The default uses the same singleton synthesis path as inline execution, whose output parity the model e2e suite checks. A re-pulled model or an upgraded binary retires the old helper automatically while already admitted requests finish. Opt out per run with `--no-resident`, or globally with `FTTS_NO_RESIDENT=1`.

**Finite buffered cohorts.** Set `FTTS_RESIDENT_BATCH_MAX=4` in concurrent clients to let
the resident collect up to four buffered x-vector requests into one shared-model synthesis
cohort. Values from 1 to 8 are supported; the default and invalid-value fallback are 1.
Each client keeps its own text, voice, language, seed, cancellation and result. The helper
gathers complete authenticated requests for up to 5 ms and uses one model owner for
synthesis. Ordinary x-vector `ftts say --output file.wav` requests join these cohorts
when this mode is selected; completed PCM still passes through the normal file writer,
progress reporting and cancellation checks. Requests arriving during generation wait for the next cohort. Raw streaming
and ICL requests form FIFO boundaries and use the serial route.

This finite mode bounds request/reply ownership to twice the configured cohort size. It
reserves output memory before synthesis, caps retained PCM across active reply writers
at 64 MiB, and charges that reservation alongside shared weights and private model state.
Memory admission can refuse a request even when the cohort has a free slot. Each reply
has its own five-second write deadline, so a stalled buffered client does not hold another
client's completed audio. Batch size is part of the resident identity and handshake.
Real-weight batch/singleton PCM parity and hardware throughput measurements remain
required before claiming a performance improvement.

**Continuous live batches.** The daemon accepts and queues clients independently of model execution. To enable
continuous batching, set `FTTS_RESIDENT_MAX_STREAMS` above one **before the daemon
starts**. For example, `export FTTS_RESIDENT_MAX_STREAMS=4` lets simultaneous `ftts say`
processes share a live execution cohort. New requests can join while earlier speech is
still running. While speech is active, at most one new admission attempt runs before
the next audio quantum, so a burst of prefills or refused requests cannot monopolize
the model owner. This setting takes precedence over `FTTS_RESIDENT_BATCH_MAX` and selects
a separate resident identity, so a warm singleton or finite helper cannot silently serve
it. One compute owner drives the shared talker, residual decoder and codec;
each request keeps its own text, language, voice reference, sampler, KV and codec state.
Both x-vector and transcript-backed ICL voices are supported. This opt-in path needs
additional memory per active request; target-host throughput, audible quality and
full-model batch/singleton parity still need measurement before increasing the default.

| Resident setting | Default | Meaning |
|---|---:|---|
| `FTTS_RESIDENT_MAX_STREAMS` | `1` | Maximum admitted model requests; accepts 1–32. One preserves the existing singleton path and ICL prompt cache. |
| `FTTS_RESIDENT_MAX_CONNECTIONS` | `16` | Combined bound on clients parsing, waiting, generating or receiving; accepts 1–128 and must cover the stream limit. |
| `FTTS_RESIDENT_QUEUE_MS` | `2` | Initial cohort collection window, in milliseconds; accepts 0–100. Active speech never waits for a new cohort to fill. |
| `FTTS_RESIDENT_QUEUE_TIMEOUT_SECS` | `30` | Maximum wait for model capacity; accepts 1–600. A cold load already started for a request is outside this queue deadline. |

The connection limit and queue settings apply to the default singleton and continuous
live modes; finite cohorts keep the bounds described above. An already running daemon
retains its startup connection and queue settings. Queued requests that exceed
their deadline, connection overload and saturated output queues report budget errors
instead of silently starting another model. Model admission checks the combined configured
payload reservation and counts shared weights once; this is not a measured process-RSS
limit. Completed requests release their private model state immediately.

The default and live modes deliver bounded PCM packets, including calls to the buffered
client API. Each connection has eight output queue slots and a separate terminal result slot;
the buffered client collects its own audio only after validating packets. A consumer
that fills its output queue fails only its own request, and a disconnected client
cancels only its own generation. A wire failure can fall back inline before audio has
reached the caller; after streamed delivery it returns an error to prevent repeated speech.

## The iOS app

`ios/` holds a native SwiftUI version of the playground, built on the same Rust engine
through a small C ABI (`crates/ftts-ffi`): on-device model download with pinned-digest
verification, all eighteen built-in voices, microphone enrollment, private bounded result
history, voice cards, and on-device synthesis.
Design, phone-vs-Mac arithmetic, and memory strategy live in `docs/IOS_APP_PLAN.md`;
build instructions in `ios/README.md`. No speed figure is claimed until one is measured
on A18-class hardware.

Voice Lab's **Voices at once** control selects one, two, or three x-vector voices
per shared execution cohort; one remains the default. Each voice keeps its own
generation state and result, and failed previews leave successful peers available.
A cohort retains its previews until that cohort finishes, trading additional memory
for shared model execution. Reference-conditioned voices still run individually.
Shared cohort timings are not presented as singleton latency estimates.

Native clients can opt into `ftts_synthesize_many_batched_with_progress` from
`crates/ftts-ffi/include/ftts_ffi.h`. It accepts 1–64 voices per call, cohorts of
1–6, per-voice result and failure callbacks, and an optional out-of-band cancellation
token. Callbacks retain the original voice index. Truncated, empty, or malformed
previews report failure rather than a completed voice. The retained sample payload
is bounded to 128 MiB per cohort, excluding allocator overhead and model state;
stop reasons, delivery counts, and cancellation remain explicit. Existing serial
entry points remain available.

## Try it in your browser

**[frankentts.com](https://frankentts.com)** (also [frankentts.pages.dev](https://frankentts.pages.dev)) runs the whole pipeline as WebAssembly — type, pick a voice, clone your own by reading a half-minute script into the mic, listen, download. Nothing you type or record leaves the tab: the model downloads once (~1.77 GB — the artifact plus only the decoder half of the codec checkpoint; the encoder side is enrollment weight the browser never reads), resumable and SHA-256-verified into browser storage, and inference is local. Honest speed note: the single-threaded wasm build ran ~0.2–0.3× real time; with codec decode fanned across a worker team the spike receipt measured ~0.4× (`frankentts-kkuq`), and this repo's own Chromium gate currently measures ≈0.5× on the threaded build — a five-second line takes about ten seconds with a progress bar. Browser threads everywhere + relaxed-SIMD int8 dot are the tracked path to real time. Desktop browsers only (~3.5 GB peak memory). The site lives in `site/`; the bindings in `cra…

The playground also imports portable **`.ftvoice` packs**, including transcript-backed
QUALITY voices created with native enrollment:

```bash
ftts enroll reference.wav --mode quality --transcript-file passage.txt -o me.ftvoice
```

Choose the pack in **Import voice**, then synthesize or preview it with the loaded model.
The browser uses its speaker embedding, verbatim reference transcript and speech codes
together. It primes the decoder from the reference for each utterance and returns only
the newly generated speech. Priming remains cancellable, including in the serial browser
engine. This needs no speech-encoder download in the browser.

**Save voice** retains the complete pack in this browser; **Export .ftvoice pack** returns
the original bytes, including an embedded recording if the pack contains one. Imports
are limited to 64 MiB, reference transcripts to 1 MiB, and saved packs to 64 MiB total;
the model's context and memory limits still apply. Existing `.spk` files and microphone
clones remain supported. Share a QUALITY voice by exporting its pack: a vector-only
share link cannot carry its reference conditioning.

## Status: faster than real time, realtime-capable end to end

The release log: v0.1.0 shipped the f32 reference engine, v0.1.1 made the model a one-command download, v0.1.2 moved that download to a pre-quantized artifact, v0.1.3 made the optimized int8 route the library-wide default, v0.1.4 crossed real time and shipped seven built-in voices; Releases v0.1.5–v0.1.8 sharpened the ship: browser download resilience, grouped-Q8 experiments, and voice cards — see the releases page for the running list. And v0.1.9 (2026-08-25) landed the realtime conversation layer — `ftts talk` streaming sessions with continuation, live PCM emission during synthesis, and a proven cancellation contract (SIGINT yields the cancelled exit code 6 with the partial audio already delivered: `say` emits a `run_error{kind:"cancelled"}` terminal event; `talk` settles the in-flight utterance with its `speak_cancelled` receipt; a second signal force-exits) — plus the post-v0.1.8 backlog: ICL QUALITY voice-pack say-side consumption groundwork, metamorphic/prosody conformance harnesses, HF-mirror download-resilience refinements — cut from green main after CI-runner starvation was root-caused and remedied. What works now:

- **Real speech out.** `ftts say` synthesizes complete utterances on Apple Silicon with the production sampling stack matching upstream runtime defaults: do_sample, temperature 0.9, top-k 50, repetition penalty 1.05, sampled subtalker.
- **Parity receipts.**
  - Talker: argmax-exact vs captured oracle activations through all 28 layers.
  - Codec: whole-utterance codes exact vs oracle at the engine level.
  - Audio: peak frame RMS 0.08578 vs 0.0859745 for the pinned PyTorch reference.
  - Streaming: codec streaming == offline, bit-identical, under all packet schedules.
- **Faster than real time on a Mac Mini M4 Pro, and getting faster quickly.** The optimized int8 route (below) is the default everywhere, library included — owner-side runs typically measure 1.4–1.6× real time on an unloaded machine (heavily loaded runs have measured 0.66–1.05×); no certified RTF row exists yet in `docs/PERF_LEDGER.md`, and first audio measures 200–225 ms after synthesis starts in the latest bench (`ttfa_ms` in robot output; PERF-007, indicative pending quiet-window re-certification). Warm model load is ~3.7 s certified (PERF-003), down from ~9 s plus a hidden requantize in v0.1.3, by widening tensors concurrently, hydrating int8 weights natively from the artifact, and loading the codec and tokenizer in parallel with the talker. Short one-shot utterances are still dominated by that load — judge throughput on a real paragraph, not on `"Hi."`. Headroom remains: the microdecoder's cache-resident hot pack and p…

### The optimized route (the default in the `ftts` binary)

Since v0.1.3 the quantized stack is the library-wide default (`ftts_kernels::route::optimized_default`), not just a CLI setting, so library consumers get the same speed path as the binary; conformance and oracle entry points pin the f32 reference route explicitly, so parity suites never measure the optimized numerics. `FTTS_INT8=0` is the master switch back to the bit-exact f32 reference. What the default route runs, with its measured evidence (one M4 Pro, this tree's own f32 reference as the comparison — local evidence, not a cross-project benchmark):

- **W8A8 int8 talker + microdecoder** (symmetric per-channel weights, dynamic per-row activations, exact i32 accumulation), fanned across a six-thread persistent worker team whose partitioning is bit-identical to serial execution at every thread count.
- **A BLAS-form f32 codec** that runs the reference's own reduction order through Accelerate: measured faster than the int8 codec arm while tracking the oracle more closely, so the codec stays full-precision by default and the int8 codec arms (`FTTS_INT8_CODEC=convnext|all`) remain opt-in A/B routes. Codec decode is pipelined with generation, and streamed output is bit-identical to offline decode.
- **SLEEF SnakeBeta** (129.6 dB SNR against libm — inaudible by a wide margin) and a startup autotuner that picks the fastest proven kernel tier per regime, cached in `~/.cache/franken_tts/`.
- **Native x86-64 kernels, dispatched at runtime** (the x86 binaries still run on any x86-64 CPU): AVX2, AVX-VNNI, and AVX-512 VNNI int8 dot products (exactly equal to the scalar route in i32, proven by `ftts robot selftest`), explicit AVX2/AVX-512 micro-kernels for the codec's f32 GEMMs, and an FMA-compiled SnakeBeta — all bit-identical to what ran before, so output does not change. Off Apple the codec gets its own core (and its own small worker team when cores are spare), the generator→codec handoff carries one packet of queue, and the worker team spins briefly before sleeping between its ~430 dispatches per frame. On a 4-vCPU Emerald Rapids cloud VM a 17.4 s paragraph went from 165 s to 33 s (0.11× → 0.52× real time; byte-identical WAV) — a self-comparison on a noisy shared host, not a certified ledger row. Real time on x86 needs more cores than that VM has.
- Every int8 kernel tier is proven exactly equal to the scalar reference in i32 by `ftts robot selftest`, on your machine, at this model's real reduction lengths.

What the default route does not promise yet: sampled outputs are *different valid renditions*, not the f32 waveform — with sixteen sampled draws per frame, any lossy weight change alters the token stream within a frame or two (measured). Objective spectral checks pass for the codec and SnakeBeta pieces; a listening-based evaluation of the full sampled path against the reference is still open (`docs/DISCREPANCIES.md`, DISC-003), which is why the reference route stays one environment variable away.

### Prepare a native microdecoder pack

After `ftts pull`, run `ftts pack` once on the machine that will synthesize speech. It follows the usual model search order, including `FTTS_MODEL_DIR`. To select a particular artifact, pass its directory or use `ftts pack /path/to/model.fttsq`. It writes a `.fttspack` in the user cache and prints its path, source-model SHA-256 and weight counts. This prepares the fused Q8 projections for all five residual-code layers and the fifteen coarse-scoring heads. The checkpoint still supplies its original embedding tables and high-precision weights used for score refinement.

On its next model load, native `ftts say` or `ftts talk` checks the installed pack against the mapped model bytes, CPU, available kernel tiers, quantization mode and selected kernel plan. Missing or invalid caches fall back to ordinary hydration. Set `FTTS_MICRO_PACK=0` before starting the process to compare the ordinary route. To try it with a fresh `say` process, pass `--no-resident`. Hardware cache residency and end-to-end speed still require measurement on each target CPU.

## Verification

Every seam of the pipeline is checked against captured ground truth, not judged by ear:

- **Pinned truth pack** with SHA-256 manifests for model weights and oracle captures.
- **Teacher-forced parity** against captured oracle activations at every seam of the graph.
- **Tolerances derived from the measured nondeterminism floor**, not picked to make tests pass.
- **DISCREPANCIES / NEGATIVE_EVIDENCE / PERF ledgers** recording what disagrees, what was ruled out, and what it costs.
- **Skip-honest test receipts**: a skipped test says why, on the record.

## Installation

**Homebrew (macOS/Linux):**

```bash
brew install dicklesworthstone/tap/franken-tts
```

**Install script (macOS/Linux):**

```bash
curl -fsSL https://raw.githubusercontent.com/Dicklesworthstone/franken_tts/main/install.sh | bash
```

**Windows (PowerShell):**

```powershell
& ([scriptblock]::Create((irm "https://raw.githubusercontent.com/Dicklesworthstone/franken_tts/main/install.ps1"))) -EasyMode
```

Downloads the release zip, verifies it against the release's own `SHA256SUMS`, installs both
binaries under `%LOCALAPPDATA%\Programs\franken_tts\bin`, and with `-EasyMode` adds that to your
user PATH (no administrator rights needed). `-Version`, `-InstallDir`, `-Force` and `-Quiet` are
also accepted.

**Cargo:**

```bash
cargo +nightly install ftts-cli --locked   # installs the `ftts` and `franken_tts` binaries
```

Prebuilt binaries cover macOS (arm64, x86_64), Linux (x86_64, arm64), and Windows (x86_64).

### Getting the model

Weights are not bundled with the binary; `ftts pull` fetches this project's pre-quantized `.fttsq` artifact plus the codec checkpoint and tokenizer files (~2.0 GB total, derived from Qwen3-TTS-12Hz-0.6B-Base, Apache-2.0 by Qwen) from the [model release](https://github.com/Dicklesworthstone/franken_tts/releases/tag/model-qwen3-tts-v1) into `~/.cache/franken_tts/model`, verifying every file's SHA-256 against the manifest embedded in the binary. The artifact packs the talker's hot projections as int8 per-output-channel and everything else verbatim, so it is 30% smaller than the raw checkpoint and is the same file `ftts convert` produces. Re-running `ftts pull` verifies and skips files already present. You can instead download the same snapshot from [Hugging Face](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) manually and point the CLI at it with `--model <dir>` or `FTTS_MODEL_DIR`.

## Cloning your voice, step by step

1. Install `ftts` (above), then fetch the model once: `ftts pull`.
2. **Record about 30 to 50 seconds of yourself reading the passage below**, in a quiet room, at your natural pace, on any device — a phone voice memo is fine. Any common format works (`.m4a`, `.mp3`, `.wav`, `.flac`).
3. Enroll it as your default voice:

   ```bash
   ftts enroll my_recording.m4a --default
   ```

   Enrollment computes a 1,024-float speaker embedding from the audio alone — **no transcript is needed**. Any container at any sample rate works — 44.1 and 48 kHz phone and Mac voice memos included. Compressed references are converted by the system decoder; `.wav` and `.flac` are read directly and resampled in-process by a windowed-sinc (Lanczos-6) kernel. Audio already at 24 kHz is passed through untouched. The enroll step warns about recordings that will clone poorly (clipping, whispering, multiple speakers). Background noise is handled for you: enrollment automatically denoises the reference with a neural model before the embedding is computed. The difference this makes is dramatic. An ordinary iPhone voice memo, recorded in a normal room with a fan and a laptop nearby, enrolls sounding like it was captured in a treated studio; there is no audible noise floor at all, and because the clone inherits its sound from the enrollment, every utterance it ever speaks keeps that cleanliness. Pass `--no-denoise` to enroll a recording exactly as given.

   **How the denoiser works.** The engine is a pure-Rust port of FastEnhancer-S (ICASSP 2026), a 207,000-parameter speech-enhancement network whose 0.8 MB weight file rides along with `ftts pull`. It works on the spectrogram: the recording is resampled to the network's native 48 kHz, split into overlapping 1,024-sample frames, and each frame's spectrum is multiplied by a complex ratio mask the network predicts as it listens (small GRUs carry memory across frames; a tiny attention layer compares frequency bands within each frame). Steady noise such as tape hiss, fan rumble, or mic self-noise gets a mask near zero; speech gets a mask near one, phase included. The cleaned spectrum is turned back into audio, resampled to 24 kHz, and only then does enrollment compute the speaker embedding. Since a cloned voice inherits its noise character from that embedding, cleaning the reference once cleans every future utterance spoken in it.

   The port is verified against its PyTorch reference at 114–125 dB SNR on every pinned fixture, which is float rounding rather than approximation ([docs/DENOISER.md](docs/DENOISER.md) has the receipts). On a test reference with white static at 15 dB SNR, the pause floor drops from −51.8 to −117.4 dBFS and the enrolled voice lands measurably closer to a clean-source enrollment than the raw recording does. Cleanup runs by default whenever the weight file is present, which a normal `ftts pull` guarantees. When it has not been pulled, the default skips cleanup rather than substituting a different engine unannounced; passing `--denoise` explicitly engages the in-tree OM-LSA spectral subtraction in that case, which needs no weights, and `FTTS_DENOISE_ENGINE=omlsa` forces that engine outright. `--no-denoise` turns all of it off. The browser playground applies the same automatic cleanup to mic enrollments, with the weights embedded in the wasm module itself.

   Re-enrolling over an existing voice asks for confirmation in a terminal, or proceeds when you pass `--overwrite`; either way the displaced voice is saved to `<path>.bak` and the write is staged-then-renamed so a crash cannot leave a half-written voice. (`--force` is separate: it only proceeds past *quality* warnings.) Use `-o name.ftvoice` instead of `--default` to keep several voices and select one per run with `--voice name.ftvoice`.
4. Speak:

   ```bash
   ftts say "Hello from my cloned voice" hello.m4a
   ```

### Choose a synthesis language

`say`, `talk`, and `make-video` accept `--language`. The choices are English, Chinese,
German, Italian, Portuguese, Spanish, Japanese, Korean, French, Russian, and `auto`.
Names and two-letter ISO aliases are case-insensitive; English remains the default.
`auto` selects the model's automatic-language prompt rather than an English prompt.

```bash
ftts say "Bonjour, comment allez-vous ?" --language fr -o bonjour.wav
ftts say "こんにちは。" --language japanese --voice me.ftvoice -o hello.wav
ftts talk --language auto
```

This conditions synthesis; it does not translate the supplied text. The selected language
reaches both inline and resident synthesis and is recorded in opt-in generation receipts.
Rust callers use `SynthesisRequest::new(text).with_language(SynthesisLanguage::French)`.
The C and browser entrypoints currently retain their English default.

For enrollment, `--language` instead describes the **reference recording** and supplies
an optional hint to the transcript verifier. It is retained in private/portable packs;
minimal packs omit it, and `auto` leaves the hint unset. A pack's reference language does
not override a later synthesis request's target language. Prompt structure is covered
against the pinned source for all choices; multilingual listening quality is not yet
certified by those structural checks.

### Select the arithmetic contract

`--math-mode strict` selects the existing canonical arithmetic path before loading the
model or starting worker threads. `--profile strict` selects it by default; the other
profiles default to `fast`. An explicit `--math-mode` overrides `FTTS_MATH_MODE`, which
overrides the profile's default.

```bash
ftts --profile strict say "A reproducible take." --seed 37 -o strict.wav
ftts --math-mode strict robot backends
```

`robot backends` reports the active route in `kernel_plan.math_mode`, and generation
receipts record it as well. Strict and fast requests use separate warm resident models;
a daemon refuses requests with a different arithmetic contract. The legacy developer
switch `FTTS_CANONICAL_NORM` still forces canonical arithmetic when present, including
when a fast mode was requested; the reported mode then remains `strict`.

Strict arithmetic retains the production sampler and its seed. Reproduction still
requires the same model artifact, engine build, ISA path, sampler version, and seed;
selecting a mode alone does not certify cross-platform audio identity.

### Stream a conversation safely

`ftts talk` keeps a warm model and accepts NDJSON operations on stdin. A first
`say` chunk with `continue:true` can hold an unfinished word until more text
arrives. `flush` also starts speech when the entire first chunk is withheld,
including CJK text without spaces; `cancel` discards that pending text even
before synthesis starts.

Use `ftts talk --icl` to use the transcript and reference codec tokens in a
QUALITY `.ftvoice` pack. Open the pack by path and send `say` chunks with
`continue:true`. Talk holds the first stable target tokens until the reference
transcript and target together cover the reference codec frames and their start
token. It then starts synthesis and accepts appends on the same utterance.
A short sentence can start immediately on `flush` or a final `say`.
The first explicit seed in a buffered prefix applies when it starts. A final
`say` can override it before synthesis starts. A refused operation preserves
the accepted text and seed. `cancel` discards pending text or stops further audio delivery.
With the flag enabled, `context_open.conditioning` reports `icl` or `xvector`. Without `--icl`, talk uses the speaker embedding from every pack.

The session retains at most **64 contexts**. Context and correlation identifiers
are limited to **256 UTF-8 bytes**, voice names or paths to **4096 bytes**, and a
text operation together with its saved suffix to **64 KiB**. Each wire frame is
limited to **1 MiB**. Initial text and continuations must also fit the engine's
token and memory admission limits, including already queued appends. A refused
operation preserves the previously accepted text so it can be flushed, cancelled,
or retried with a shorter chunk.

Cancellation receipts include only text that the generator accepted; queueing an
append alone does not add it to the spoken-prefix estimate. An unexpected engine
refusal fails the utterance explicitly, and a cancelled or failed turn cannot
leave an unfinished suffix attached to the next turn. The prefix remains an
estimate of consumed text, not a word-level alignment of the delivered audio.

Drain both the PCM channel and stdout events while the session runs. Output
writes, opening an audio pipe, and delivery fences have a **five-second stall
deadline**. An unconfirmed drain aborts the session with transport exit code `9`
instead of reporting settled delivery or starting another utterance. Restart the
process after a transport failure; an OS write already in progress may remain
blocked until the process exits. Idle input and model loading are not subject to
this output deadline. Event sequence numbers follow their order on stdout.

### Phone-ready G.711 audio

Render an IVR prompt directly to a phone-ready file, or stream the same format on
stdout while synthesis runs:

```bash
ftts say "Your appointment is confirmed." -o confirmation.ulaw
ftts say "Please hold." --format mulaw-8khz --stream raw > hold.ulaw 2> hold-events.ndjson
```

`.ulaw` and `.mulaw` select **mono 8 kHz G.711 mu-law** automatically. For raw
stdout, choose `--format mulaw-8khz`; the default remains `s16le` at 24 kHz.
The encoder writes and flushes **160-byte, 20 ms packets** through the same
output path for resident and in-process synthesis. File and stream mu-law bytes
are identical for the same native PCM, without WAV tail trimming or a system
encoder. An explicit format that contradicts the output extension is refused
before model loading. An extensionless file can use `--format mulaw-8khz`.

For a one-shot mu-law run, `audio_chunk` reports `format`, `sample_rate_hz:8000`,
`samples`, and `sample_index` alongside its byte range. `samples` counts valid
8 kHz samples, excluding any `0xff` silence padding in a short final packet.
`packet_frames` continues to describe the source codec packet size; each emitted
phone packet is 160 bytes regardless of that setting. `run_complete.samples`
and `duration_ms` use the output rate, while `audio_bytes` includes padding.
The `frames` count still refers to native 80 ms model frames. Interrupted or
failed runs retain bytes already written and discard pending filter state.
Raw mode keeps events on stderr and retains the five-second stalled-write
deadline; consumers must drain both pipes.

For a warm conversation session, select the same encoding at startup:

```bash
ftts talk --format mulaw-8khz --pcm-out call.ulaw
```

The separate audio channel carries the same mu-law packets. It also works on inherited fd 3
when `--pcm-out` is omitted. Send the usual `open` and `say` operations on stdin,
keep stdin open during the conversation, and drain stdout events alongside audio.
The stream is headerless: the caller supplies its phone transport's framing and
pacing. Pipes can split or combine writes, so readers should assemble 160 bytes
per packet. The default `--format s16le` remains mono 24 kHz PCM.

`session_start.pcm` declares the negotiated format:

```json
{"format":"mulaw-8khz","rate":8000,"channels":1,"packet_samples":160,"packet_bytes":160,"packet_ms":20}
```

Each mu-law `audio` event reports `bytes:160`, `samples:160`, and an utterance-local
`sample_index` at 8 kHz. Its `byte_offset` stays session-global. `frames` counts
**completed 80 ms model frames**, so the first four phone packets report
`0, 0, 0, 1`; `frame_index` identifies the model frame containing the packet's
first sample. On cancellation, `audio_ms` includes delivered partial model frames,
while `frames_delivered` counts only complete ones. The spoken-text estimate
remains an upper bound and includes the filter's lookahead into a later frame.

Conversion runs entirely in Rust after native codec decoding: a stateful
193-tap polyphase FIR decimates 24 kHz to 8 kHz, then G.711 companding produces
the bytes. Its 4 ms lookahead is compensated in the sample timeline; successful
completion flushes the delayed samples without extending the utterance. Errors
and cancellation discard pending conversion state. Twenty milliseconds describes
the packet's audio duration: the model still generates 80 ms frames, and packets
are delivered as available. This option does not change inference cadence or
promise a 20 ms response time.

Embedding callers can use `ftts_cli::telephony::MulawPacketSink` as a
`synth::PcmPacketSink`. Its blocking callback receives `(&[u8; 160], valid_samples)`,
provides backpressure, and can return an error to stop synthesis. Pass a fresh
adapter as `Some(&mut sink)` to `synth::synthesize`; successful synthesis finalizes
it automatically, and no whole-utterance PCM buffer is retained. For a custom
native PCM producer, `ftts_core::telephony::Mulaw8KhzEncoder` accepts arbitrary
chunk boundaries and exposes explicit `push`, `finish`, and `reset` operations.

To listen to the exact phone-channel bytes or prepare existing PCM for a matched
comparison, use the model-free converter:

```bash
ftts prepare-telephony reference.wav --ulaw-out reference.ulaw --wav-out reference-phone.wav
ftts prepare-telephony call.ulaw --input-format mulaw-8khz \
  --ulaw-out call-copy.ulaw --wav-out call-phone.wav
```

The default `pcm` input accepts PCM WAV or FLAC and uses the same band-limited
G.711 encoder. `--input-format mulaw-8khz` copies an existing capture exactly and
decodes its bytes to an 8 kHz PCM WAV; it does not run another lossy encoding
pass. Raw captures must contain complete 160-byte packets. They carry no valid
length metadata, so every captured byte, including trailing silence, becomes a
playback sample. For PCM input, the playback WAV excludes terminal packet
padding. Both output paths must be new files. One JSON receipt on stdout records
source and output SHA-256 hashes, the channel profile, packet count, valid sample
count, and padding count. No model, voice, or external audio encoder is needed.

The `telephony_mulaw_8khz` listening-panel instance compares both systems after
the same phone channel, using the existing naturalness and WER margins. See
[the telephony panel instructions](docs/CONFORMANCE_AND_LISTENING.md#telephony-output-profile).

### Give an explicit pronunciation

Use repeatable `--pronounce SURFACE=SPOKEN` rules with `--normalize locale-aware`
on `say`, `make-video`, or `talk`:

```bash
ftts --normalize locale-aware say "Our GPU supports CUDA." \
  --pronounce "GPU=gee pee you" --pronounce "CUDA=coo dah" -o explanation.wav
```

These are literal, case-sensitive spoken replacements. Surface keys match after Unicode
NFC normalization; the longest match at each position wins, and inserted spoken text is
never matched again. The rules apply only to the requested speech, including when using
an ICL voice, and leave the reference transcript untouched. They do not automatically
expand numbers, currencies, mathematics, or arbitrary locale conventions.

The CLI rejects duplicate surface keys and accepts at most 64 rules with 1,024 UTF-8 bytes
per surface/replacement. `say` and `make-video` bound both input and rewritten text to
1 MiB before synthesis; `--check` estimates admission using the same rewritten text.

For a conversation, configure the rules once when starting the session:

```bash
ftts --normalize locale-aware talk --pronounce "New York=new york" \
  --pronounce "GPU=gee pee you" --pcm-out conversation.pcm
```

Every utterance uses those rules. A phrase split across `continue:true` chunks is kept
until its pronunciation is unambiguous; `flush` or `continue:false` releases the remaining
text. With rules enabled, the session streams only at preserved ASCII-space boundaries.
Tabs, newlines, and text without such a boundary remain buffered until a safe space or
flush. The saved source text plus the new operation, and each rewritten chunk, are
bounded to 64 KiB. Refused text leaves the prior suffix intact for retry or cancellation.

Both file output and `ftts say --stream raw` use the warm resident engine with the same pronunciation rules. The CLI writes decoded packets through the selected WAV or G.711 encoder, or flushes native PCM to stdout during synthesis. A connection failure after delivery returns an error and preserves the audio already written. Interrupted WAV renders keep a playable partial WAV; mu-law renders keep the delivered byte prefix. Compressed output is encoded only after clean completion.
The rules apply to synthesized speech. `make-video --audio` uses existing audio.
Events report counts and rule names without logging the replacement text.

### Expand numbers and currency amounts

Select a text locale explicitly to expand common written numbers before tokenization:

```bash
ftts --normalize locale-aware say 'The total is $105.25, with a 5% discount.' \
  --text-locale en-US -o invoice.wav
ftts --normalize locale-aware say 'There are 105 items.' \
  --text-locale en-GB --check
```

`en-US` produces “one hundred five”; `en-GB` produces “one hundred and five”.
Both support integers of up to 12 digits, correctly grouped commas, signed numbers,
decimals with up to 12 individually spoken fractional digits, percentages, and attached
`# franken_tts

![franken_tts](assets/frankentts_illustration.webp)

**A pure-Rust, memory-safe, CPU-only runtime for one text-to-speech model: [Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base). Zero-shot voice cloning with no Python, no ML framework, and no GPU at inference.**

[![License: MIT + rider](https://img.shields.io/badge/license-MIT%20%2B%20rider-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-nightly-orange.svg)](https://www.rust-lang.org/)
[![Version](https://img.shields.io/badge/version-0.1.12-green.svg)](https://github.com/Dicklesworthstone/franken_tts/releases)

```bash
# macOS / Linux
curl -fsSL https://raw.githubusercontent.com/Dicklesworthstone/franken_tts/main/install.sh | bash

# macOS / Linux, via Homebrew
brew install dicklesworthstone/tap/franken-tts
```

```powershell
# Windows
& ([scriptblock]::Create((irm "https://raw.githubusercontent.com/Dicklesworthstone/franken_tts/main/install.ps1"))) -EasyMode
```

Sibling of [franken_ocr](https://github.com/Dicklesworthstone/franken_ocr) and franken_whisper: one fixed model revision, model-specific kernels, and no pretense of being a general speech framework.

---

## TL;DR

**The problem.** Running a modern voice-cloning TTS model normally means dragging in Python, PyTorch, and a GPU for a 0.6B-parameter model. And Qwen3-TTS's public story of "a 12.5 Hz model" hides its real CPU cost: a **15-step autoregressive residual-code microdecoder inside every 80 ms frame**. The 28-layer talker runs once, then a 5-layer code predictor runs *fifteen sequential times* (per-depth embeddings, per-depth 2,048-way heads), then a causal codec decodes. First-order Q8 weight traffic is ≈1.65 GB per frame; the microdecoder body accounts for ~1.18 GB of it, reread 15×.

**The solution.** `franken_tts` reimplements the whole pipeline in safe Rust, verified seam-by-seam against the upstream PyTorch model, and treats that hidden microdecoder as the primary optimization target rather than a liability: cache-resident hot-packing, per-depth quantization, and **FrankenMTP**, speculative block drafting that the 5-layer predictor itself verifies exactly in a single causal pass. Per-depth quantization ships today as the default int8 route. The other two are still ahead: the cache-resident hot pack is designed but unimplemented, and FrankenMTP's drafter and block-verification primitives exist in-tree without being wired into the generation path. The bit-exact f32 reference engine stays one environment variable away.

| Why franken_tts | |
|---|---|
| **Faster than real time on CPU** | Speech synthesizes faster than it plays on a Mac Mini M4 Pro — no GPU, and the biggest optimization is still ahead. |
| **One binary, no runtime deps** | `ftts say "text" --voice v.spk -o out.wav`. No Python, no PyTorch, no CUDA. |
| **Memory-safe** | Pure Rust, end to end. |
| **Verified against the oracle** | Argmax-exact talker parity vs oracle through all 28 layers; whole-utterance codec codes exact vs oracle; audio envelope checked against the pinned PyTorch reference. |
| **Deterministic streaming** | Codec streaming output is bit-identical to offline decoding under every packet schedule. |
| **Agent-first** | `ftts robot schema` emits NDJSON events with stable exit codes. |

## Quick example

Three commands, no configuration:

```bash
ftts pull                              # one-time: fetch the quantized model (~2.0 GB, SHA-256 verified)
ftts say "Now is the time for all good men to come to the aid of the agents" out.m4a
```

That speaks immediately with **matt**, the built-in default voice. Eighteen built-ins ship in the binary — `matt` (the default), `james`, `leo`, `robert`, `liam`, `anthony`, `russell`, `steve`, `daniel`, `laurence`, `jack`, `michael`, and `denzel` (masculine), plus `judy`, `aria`, `ember`, `meryl`, and `jodie` (feminine) — selectable by name with `--voice`:

```bash
ftts say --voice james "Uh, excuse me, I was here first." test.m4a && afplay test.m4a
ftts say --voice judy  "Same sentence, different voice."   judy.m4a && afplay judy.m4a
```

Note that `--voice` is an option of `ftts say` (two dashes, before the text), not of your audio player. Clone your own voice from any recording you have the right to use, and it becomes the default:

```bash
ftts enroll voice_memo.m4a --default   # your voice replaces the built-in default
ftts say "Hello in my own voice" hello.m4a
ftts say --voice matt "And back to a built-in one" matt.m4a
```

`ftts voices` lists the built-ins with a one-line character each (one NDJSON `preset_voices` event when piped), and `ftts voices --preview aria` renders the fixed preview sentence in a voice — the same sentence the playground's ▶ controls play, so a voice sounds the same on both — to `ftts-preview-aria.wav` (or `-o` any `say` output format). The built-ins are ordinary enrolled x-vectors, each approved by listening before it shipped. The model installs into `~/.cache/franken_tts/model` and every command finds it there automatically; `--model` and `FTTS_MODEL_DIR` remain available to point elsewhere.

The output format follows the extension. `.wav` comes straight from the built-in pure-Rust encoder; `.ulaw` and `.mulaw` produce native, headerless 8 kHz G.711 mu-law for phone systems. `.m4a`, `.mp3`, and `.flac` are converted from WAV by whichever system encoder is present (`afconvert` on macOS, `ffmpeg`, `lame`, `flac`), and if none is found you get an error naming the tools rather than a silently different format. Generation stops at the model's EOS, with a text-proportional frame cap as a backstop; set `FTTS_MAX_FRAMES` only when you want an exact cap. `--model`, `--voice`, and `-o` remain available for explicit control.

### Share videos: `ftts make-video`

One command turns a sentence into a share-ready 1080p video — the FrankenTTS artwork with a slow Ken Burns drift, a live waveform of the speech, and the voice's name on a pill:

```bash
ftts make-video "FrankenTTS renders its own share videos now." demo.mp4 --voice aria
ftts make-video --audio existing.wav --label "My Voice" clip.mp4   # render audio you already have
```

Every frame is drawn by memory-safe Rust inside the binary — the embedded illustration (QOI), the waveform, and the text (IBM Plex via `fmd-font`, rasterized in-process). Only the final H.264+AAC encode uses a system encoder, under the same contract as `.m4a` output: `.mp4` needs `ffmpeg`, while a `.y4m` output path renders natively with a `.wav` beside it and needs no encoder at all. Custom voices work exactly as in `say`, so a clip of your own cloned voice carries the project's look when you share it.

### Voice cards: `ftts card`

A voice card is a picture that carries the voice itself. The green mosaic in the image IS the 1,024-float speaker embedding, written at two bits per cell across a 144×144 grid with QR-style finder patterns and interleaved Reed-Solomon error correction, so the card survives screenshots and messaging-app recompression; a lossless PNG chunk in the same file is used first when the bytes arrive intact. The format is shared with the iOS app — a card exported here imports on a phone from Photos, and a card shared from a phone imports here:

```bash
ftts card export aria -o aria-card.png          # any preset, or a .spk file
ftts card export my_voice.spk --name "Jeff"     # name is written into the card
ftts card import aria-card.png                  # writes aria.spk next to the image
ftts say "Hello from a picture." --voice aria-card.png   # or skip the import entirely
```

The two encoders are bit-identical by pinned test (`crates/ftts-voicecard`), and import decodes PNG and JPEG. Cards hold only the small voiceprint, never a recording; share only voices that are yours to share.

### Warm starts: the resident engine

The first `ftts say` of a session pays the model load; when it finishes, the loaded model stays behind in a small helper process, and the next `say` starts synthesizing at once instead of spending seconds reloading weights. The helper is spawned from the same binary, listens only on a loopback port recorded in a file that only your user can read, keeps no record of what it spoke, and exits on its own after ten minutes without a request (`FTTS_RESIDENT_IDLE_SECS` adjusts the window). The default uses the same singleton synthesis path as inline execution, whose output parity the model e2e suite checks. A re-pulled model or an upgraded binary retires the old helper automatically while already admitted requests finish. Opt out per run with `--no-resident`, or globally with `FTTS_NO_RESIDENT=1`.

**Finite buffered cohorts.** Set `FTTS_RESIDENT_BATCH_MAX=4` in concurrent clients to let
the resident collect up to four buffered x-vector requests into one shared-model synthesis
cohort. Values from 1 to 8 are supported; the default and invalid-value fallback are 1.
Each client keeps its own text, voice, language, seed, cancellation and result. The helper
gathers complete authenticated requests for up to 5 ms and uses one model owner for
synthesis. Ordinary x-vector `ftts say --output file.wav` requests join these cohorts
when this mode is selected; completed PCM still passes through the normal file writer,
progress reporting and cancellation checks. Requests arriving during generation wait for the next cohort. Raw streaming
and ICL requests form FIFO boundaries and use the serial route.

This finite mode bounds request/reply ownership to twice the configured cohort size. It
reserves output memory before synthesis, caps retained PCM across active reply writers
at 64 MiB, and charges that reservation alongside shared weights and private model state.
Memory admission can refuse a request even when the cohort has a free slot. Each reply
has its own five-second write deadline, so a stalled buffered client does not hold another
client's completed audio. Batch size is part of the resident identity and handshake.
Real-weight batch/singleton PCM parity and hardware throughput measurements remain
required before claiming a performance improvement.

**Continuous live batches.** The daemon accepts and queues clients independently of model execution. To enable
continuous batching, set `FTTS_RESIDENT_MAX_STREAMS` above one **before the daemon
starts**. For example, `export FTTS_RESIDENT_MAX_STREAMS=4` lets simultaneous `ftts say`
processes share a live execution cohort. New requests can join while earlier speech is
still running. While speech is active, at most one new admission attempt runs before
the next audio quantum, so a burst of prefills or refused requests cannot monopolize
the model owner. This setting takes precedence over `FTTS_RESIDENT_BATCH_MAX` and selects
a separate resident identity, so a warm singleton or finite helper cannot silently serve
it. One compute owner drives the shared talker, residual decoder and codec;
each request keeps its own text, language, voice reference, sampler, KV and codec state.
Both x-vector and transcript-backed ICL voices are supported. This opt-in path needs
additional memory per active request; target-host throughput, audible quality and
full-model batch/singleton parity still need measurement before increasing the default.

| Resident setting | Default | Meaning |
|---|---:|---|
| `FTTS_RESIDENT_MAX_STREAMS` | `1` | Maximum admitted model requests; accepts 1–32. One preserves the existing singleton path and ICL prompt cache. |
| `FTTS_RESIDENT_MAX_CONNECTIONS` | `16` | Combined bound on clients parsing, waiting, generating or receiving; accepts 1–128 and must cover the stream limit. |
| `FTTS_RESIDENT_QUEUE_MS` | `2` | Initial cohort collection window, in milliseconds; accepts 0–100. Active speech never waits for a new cohort to fill. |
| `FTTS_RESIDENT_QUEUE_TIMEOUT_SECS` | `30` | Maximum wait for model capacity; accepts 1–600. A cold load already started for a request is outside this queue deadline. |

The connection limit and queue settings apply to the default singleton and continuous
live modes; finite cohorts keep the bounds described above. An already running daemon
retains its startup connection and queue settings. Queued requests that exceed
their deadline, connection overload and saturated output queues report budget errors
instead of silently starting another model. Model admission checks the combined configured
payload reservation and counts shared weights once; this is not a measured process-RSS
limit. Completed requests release their private model state immediately.

The default and live modes deliver bounded PCM packets, including calls to the buffered
client API. Each connection has eight output queue slots and a separate terminal result slot;
the buffered client collects its own audio only after validating packets. A consumer
that fills its output queue fails only its own request, and a disconnected client
cancels only its own generation. A wire failure can fall back inline before audio has
reached the caller; after streamed delivery it returns an error to prevent repeated speech.

## The iOS app

`ios/` holds a native SwiftUI version of the playground, built on the same Rust engine
through a small C ABI (`crates/ftts-ffi`): on-device model download with pinned-digest
verification, all eighteen built-in voices, microphone enrollment, private bounded result
history, voice cards, and on-device synthesis.
Design, phone-vs-Mac arithmetic, and memory strategy live in `docs/IOS_APP_PLAN.md`;
build instructions in `ios/README.md`. No speed figure is claimed until one is measured
on A18-class hardware.

Voice Lab's **Voices at once** control selects one, two, or three x-vector voices
per shared execution cohort; one remains the default. Each voice keeps its own
generation state and result, and failed previews leave successful peers available.
A cohort retains its previews until that cohort finishes, trading additional memory
for shared model execution. Reference-conditioned voices still run individually.
Shared cohort timings are not presented as singleton latency estimates.

Native clients can opt into `ftts_synthesize_many_batched_with_progress` from
`crates/ftts-ffi/include/ftts_ffi.h`. It accepts 1–64 voices per call, cohorts of
1–6, per-voice result and failure callbacks, and an optional out-of-band cancellation
token. Callbacks retain the original voice index. Truncated, empty, or malformed
previews report failure rather than a completed voice. The retained sample payload
is bounded to 128 MiB per cohort, excluding allocator overhead and model state;
stop reasons, delivery counts, and cancellation remain explicit. Existing serial
entry points remain available.

## Try it in your browser

**[frankentts.com](https://frankentts.com)** (also [frankentts.pages.dev](https://frankentts.pages.dev)) runs the whole pipeline as WebAssembly — type, pick a voice, clone your own by reading a half-minute script into the mic, listen, download. Nothing you type or record leaves the tab: the model downloads once (~1.77 GB — the artifact plus only the decoder half of the codec checkpoint; the encoder side is enrollment weight the browser never reads), resumable and SHA-256-verified into browser storage, and inference is local. Honest speed note: the single-threaded wasm build ran ~0.2–0.3× real time; with codec decode fanned across a worker team the spike receipt measured ~0.4× (`frankentts-kkuq`), and this repo's own Chromium gate currently measures ≈0.5× on the threaded build — a five-second line takes about ten seconds with a progress bar. Browser threads everywhere + relaxed-SIMD int8 dot are the tracked path to real time. Desktop browsers only (~3.5 GB peak memory). The site lives in `site/`; the bindings in `cra…

The playground also imports portable **`.ftvoice` packs**, including transcript-backed
QUALITY voices created with native enrollment:

```bash
ftts enroll reference.wav --mode quality --transcript-file passage.txt -o me.ftvoice
```

Choose the pack in **Import voice**, then synthesize or preview it with the loaded model.
The browser uses its speaker embedding, verbatim reference transcript and speech codes
together. It primes the decoder from the reference for each utterance and returns only
the newly generated speech. Priming remains cancellable, including in the serial browser
engine. This needs no speech-encoder download in the browser.

**Save voice** retains the complete pack in this browser; **Export .ftvoice pack** returns
the original bytes, including an embedded recording if the pack contains one. Imports
are limited to 64 MiB, reference transcripts to 1 MiB, and saved packs to 64 MiB total;
the model's context and memory limits still apply. Existing `.spk` files and microphone
clones remain supported. Share a QUALITY voice by exporting its pack: a vector-only
share link cannot carry its reference conditioning.

## Status: faster than real time, realtime-capable end to end

The release log: v0.1.0 shipped the f32 reference engine, v0.1.1 made the model a one-command download, v0.1.2 moved that download to a pre-quantized artifact, v0.1.3 made the optimized int8 route the library-wide default, v0.1.4 crossed real time and shipped seven built-in voices; Releases v0.1.5–v0.1.8 sharpened the ship: browser download resilience, grouped-Q8 experiments, and voice cards — see the releases page for the running list. And v0.1.9 (2026-08-25) landed the realtime conversation layer — `ftts talk` streaming sessions with continuation, live PCM emission during synthesis, and a proven cancellation contract (SIGINT yields the cancelled exit code 6 with the partial audio already delivered: `say` emits a `run_error{kind:"cancelled"}` terminal event; `talk` settles the in-flight utterance with its `speak_cancelled` receipt; a second signal force-exits) — plus the post-v0.1.8 backlog: ICL QUALITY voice-pack say-side consumption groundwork, metamorphic/prosody conformance harnesses, HF-mirror download-resilience refinements — cut from green main after CI-runner starvation was root-caused and remedied. What works now:

- **Real speech out.** `ftts say` synthesizes complete utterances on Apple Silicon with the production sampling stack matching upstream runtime defaults: do_sample, temperature 0.9, top-k 50, repetition penalty 1.05, sampled subtalker.
- **Parity receipts.**
  - Talker: argmax-exact vs captured oracle activations through all 28 layers.
  - Codec: whole-utterance codes exact vs oracle at the engine level.
  - Audio: peak frame RMS 0.08578 vs 0.0859745 for the pinned PyTorch reference.
  - Streaming: codec streaming == offline, bit-identical, under all packet schedules.
- **Faster than real time on a Mac Mini M4 Pro, and getting faster quickly.** The optimized int8 route (below) is the default everywhere, library included — owner-side runs typically measure 1.4–1.6× real time on an unloaded machine (heavily loaded runs have measured 0.66–1.05×); no certified RTF row exists yet in `docs/PERF_LEDGER.md`, and first audio measures 200–225 ms after synthesis starts in the latest bench (`ttfa_ms` in robot output; PERF-007, indicative pending quiet-window re-certification). Warm model load is ~3.7 s certified (PERF-003), down from ~9 s plus a hidden requantize in v0.1.3, by widening tensors concurrently, hydrating int8 weights natively from the artifact, and loading the codec and tokenizer in parallel with the talker. Short one-shot utterances are still dominated by that load — judge throughput on a real paragraph, not on `"Hi."`. Headroom remains: the microdecoder's cache-resident hot pack and p…

### The optimized route (the default in the `ftts` binary)

Since v0.1.3 the quantized stack is the library-wide default (`ftts_kernels::route::optimized_default`), not just a CLI setting, so library consumers get the same speed path as the binary; conformance and oracle entry points pin the f32 reference route explicitly, so parity suites never measure the optimized numerics. `FTTS_INT8=0` is the master switch back to the bit-exact f32 reference. What the default route runs, with its measured evidence (one M4 Pro, this tree's own f32 reference as the comparison — local evidence, not a cross-project benchmark):

- **W8A8 int8 talker + microdecoder** (symmetric per-channel weights, dynamic per-row activations, exact i32 accumulation), fanned across a six-thread persistent worker team whose partitioning is bit-identical to serial execution at every thread count.
- **A BLAS-form f32 codec** that runs the reference's own reduction order through Accelerate: measured faster than the int8 codec arm while tracking the oracle more closely, so the codec stays full-precision by default and the int8 codec arms (`FTTS_INT8_CODEC=convnext|all`) remain opt-in A/B routes. Codec decode is pipelined with generation, and streamed output is bit-identical to offline decode.
- **SLEEF SnakeBeta** (129.6 dB SNR against libm — inaudible by a wide margin) and a startup autotuner that picks the fastest proven kernel tier per regime, cached in `~/.cache/franken_tts/`.
- **Native x86-64 kernels, dispatched at runtime** (the x86 binaries still run on any x86-64 CPU): AVX2, AVX-VNNI, and AVX-512 VNNI int8 dot products (exactly equal to the scalar route in i32, proven by `ftts robot selftest`), explicit AVX2/AVX-512 micro-kernels for the codec's f32 GEMMs, and an FMA-compiled SnakeBeta — all bit-identical to what ran before, so output does not change. Off Apple the codec gets its own core (and its own small worker team when cores are spare), the generator→codec handoff carries one packet of queue, and the worker team spins briefly before sleeping between its ~430 dispatches per frame. On a 4-vCPU Emerald Rapids cloud VM a 17.4 s paragraph went from 165 s to 33 s (0.11× → 0.52× real time; byte-identical WAV) — a self-comparison on a noisy shared host, not a certified ledger row. Real time on x86 needs more cores than that VM has.
- Every int8 kernel tier is proven exactly equal to the scalar reference in i32 by `ftts robot selftest`, on your machine, at this model's real reduction lengths.

What the default route does not promise yet: sampled outputs are *different valid renditions*, not the f32 waveform — with sixteen sampled draws per frame, any lossy weight change alters the token stream within a frame or two (measured). Objective spectral checks pass for the codec and SnakeBeta pieces; a listening-based evaluation of the full sampled path against the reference is still open (`docs/DISCREPANCIES.md`, DISC-003), which is why the reference route stays one environment variable away.

### Prepare a native microdecoder pack

After `ftts pull`, run `ftts pack` once on the machine that will synthesize speech. It follows the usual model search order, including `FTTS_MODEL_DIR`. To select a particular artifact, pass its directory or use `ftts pack /path/to/model.fttsq`. It writes a `.fttspack` in the user cache and prints its path, source-model SHA-256 and weight counts. This prepares the fused Q8 projections for all five residual-code layers and the fifteen coarse-scoring heads. The checkpoint still supplies its original embedding tables and high-precision weights used for score refinement.

On its next model load, native `ftts say` or `ftts talk` checks the installed pack against the mapped model bytes, CPU, available kernel tiers, quantization mode and selected kernel plan. Missing or invalid caches fall back to ordinary hydration. Set `FTTS_MICRO_PACK=0` before starting the process to compare the ordinary route. To try it with a fresh `say` process, pass `--no-resident`. Hardware cache residency and end-to-end speed still require measurement on each target CPU.

## Verification

Every seam of the pipeline is checked against captured ground truth, not judged by ear:

- **Pinned truth pack** with SHA-256 manifests for model weights and oracle captures.
- **Teacher-forced parity** against captured oracle activations at every seam of the graph.
- **Tolerances derived from the measured nondeterminism floor**, not picked to make tests pass.
- **DISCREPANCIES / NEGATIVE_EVIDENCE / PERF ledgers** recording what disagrees, what was ruled out, and what it costs.
- **Skip-honest test receipts**: a skipped test says why, on the record.

## Installation

**Homebrew (macOS/Linux):**

```bash
brew install dicklesworthstone/tap/franken-tts
```

**Install script (macOS/Linux):**

```bash
curl -fsSL https://raw.githubusercontent.com/Dicklesworthstone/franken_tts/main/install.sh | bash
```

**Windows (PowerShell):**

```powershell
& ([scriptblock]::Create((irm "https://raw.githubusercontent.com/Dicklesworthstone/franken_tts/main/install.ps1"))) -EasyMode
```

Downloads the release zip, verifies it against the release's own `SHA256SUMS`, installs both
binaries under `%LOCALAPPDATA%\Programs\franken_tts\bin`, and with `-EasyMode` adds that to your
user PATH (no administrator rights needed). `-Version`, `-InstallDir`, `-Force` and `-Quiet` are
also accepted.

**Cargo:**

```bash
cargo +nightly install ftts-cli --locked   # installs the `ftts` and `franken_tts` binaries
```

Prebuilt binaries cover macOS (arm64, x86_64), Linux (x86_64, arm64), and Windows (x86_64).

### Getting the model

Weights are not bundled with the binary; `ftts pull` fetches this project's pre-quantized `.fttsq` artifact plus the codec checkpoint and tokenizer files (~2.0 GB total, derived from Qwen3-TTS-12Hz-0.6B-Base, Apache-2.0 by Qwen) from the [model release](https://github.com/Dicklesworthstone/franken_tts/releases/tag/model-qwen3-tts-v1) into `~/.cache/franken_tts/model`, verifying every file's SHA-256 against the manifest embedded in the binary. The artifact packs the talker's hot projections as int8 per-output-channel and everything else verbatim, so it is 30% smaller than the raw checkpoint and is the same file `ftts convert` produces. Re-running `ftts pull` verifies and skips files already present. You can instead download the same snapshot from [Hugging Face](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) manually and point the CLI at it with `--model <dir>` or `FTTS_MODEL_DIR`.

## Cloning your voice, step by step

1. Install `ftts` (above), then fetch the model once: `ftts pull`.
2. **Record about 30 to 50 seconds of yourself reading the passage below**, in a quiet room, at your natural pace, on any device — a phone voice memo is fine. Any common format works (`.m4a`, `.mp3`, `.wav`, `.flac`).
3. Enroll it as your default voice:

   ```bash
   ftts enroll my_recording.m4a --default
   ```

   Enrollment computes a 1,024-float speaker embedding from the audio alone — **no transcript is needed**. Any container at any sample rate works — 44.1 and 48 kHz phone and Mac voice memos included. Compressed references are converted by the system decoder; `.wav` and `.flac` are read directly and resampled in-process by a windowed-sinc (Lanczos-6) kernel. Audio already at 24 kHz is passed through untouched. The enroll step warns about recordings that will clone poorly (clipping, whispering, multiple speakers). Background noise is handled for you: enrollment automatically denoises the reference with a neural model before the embedding is computed. The difference this makes is dramatic. An ordinary iPhone voice memo, recorded in a normal room with a fan and a laptop nearby, enrolls sounding like it was captured in a treated studio; there is no audible noise floor at all, and because the clone inherits its sound from the enrollment, every utterance it ever speaks keeps that cleanliness. Pass `--no-denoise` to enroll a recording exactly as given.

   **How the denoiser works.** The engine is a pure-Rust port of FastEnhancer-S (ICASSP 2026), a 207,000-parameter speech-enhancement network whose 0.8 MB weight file rides along with `ftts pull`. It works on the spectrogram: the recording is resampled to the network's native 48 kHz, split into overlapping 1,024-sample frames, and each frame's spectrum is multiplied by a complex ratio mask the network predicts as it listens (small GRUs carry memory across frames; a tiny attention layer compares frequency bands within each frame). Steady noise such as tape hiss, fan rumble, or mic self-noise gets a mask near zero; speech gets a mask near one, phase included. The cleaned spectrum is turned back into audio, resampled to 24 kHz, and only then does enrollment compute the speaker embedding. Since a cloned voice inherits its noise character from that embedding, cleaning the reference once cleans every future utterance spoken in it.

   The port is verified against its PyTorch reference at 114–125 dB SNR on every pinned fixture, which is float rounding rather than approximation ([docs/DENOISER.md](docs/DENOISER.md) has the receipts). On a test reference with white static at 15 dB SNR, the pause floor drops from −51.8 to −117.4 dBFS and the enrolled voice lands measurably closer to a clean-source enrollment than the raw recording does. Cleanup runs by default whenever the weight file is present, which a normal `ftts pull` guarantees. When it has not been pulled, the default skips cleanup rather than substituting a different engine unannounced; passing `--denoise` explicitly engages the in-tree OM-LSA spectral subtraction in that case, which needs no weights, and `FTTS_DENOISE_ENGINE=omlsa` forces that engine outright. `--no-denoise` turns all of it off. The browser playground applies the same automatic cleanup to mic enrollments, with the weights embedded in the wasm module itself.

   Re-enrolling over an existing voice asks for confirmation in a terminal, or proceeds when you pass `--overwrite`; either way the displaced voice is saved to `<path>.bak` and the write is staged-then-renamed so a crash cannot leave a half-written voice. (`--force` is separate: it only proceeds past *quality* warnings.) Use `-o name.ftvoice` instead of `--default` to keep several voices and select one per run with `--voice name.ftvoice`.
4. Speak:

   ```bash
   ftts say "Hello from my cloned voice" hello.m4a
   ```

### Choose a synthesis language

`say`, `talk`, and `make-video` accept `--language`. The choices are English, Chinese,
German, Italian, Portuguese, Spanish, Japanese, Korean, French, Russian, and `auto`.
Names and two-letter ISO aliases are case-insensitive; English remains the default.
`auto` selects the model's automatic-language prompt rather than an English prompt.

```bash
ftts say "Bonjour, comment allez-vous ?" --language fr -o bonjour.wav
ftts say "こんにちは。" --language japanese --voice me.ftvoice -o hello.wav
ftts talk --language auto
```

This conditions synthesis; it does not translate the supplied text. The selected language
reaches both inline and resident synthesis and is recorded in opt-in generation receipts.
Rust callers use `SynthesisRequest::new(text).with_language(SynthesisLanguage::French)`.
The C and browser entrypoints currently retain their English default.

For enrollment, `--language` instead describes the **reference recording** and supplies
an optional hint to the transcript verifier. It is retained in private/portable packs;
minimal packs omit it, and `auto` leaves the hint unset. A pack's reference language does
not override a later synthesis request's target language. Prompt structure is covered
against the pinned source for all choices; multilingual listening quality is not yet
certified by those structural checks.

### Select the arithmetic contract

`--math-mode strict` selects the existing canonical arithmetic path before loading the
model or starting worker threads. `--profile strict` selects it by default; the other
profiles default to `fast`. An explicit `--math-mode` overrides `FTTS_MATH_MODE`, which
overrides the profile's default.

```bash
ftts --profile strict say "A reproducible take." --seed 37 -o strict.wav
ftts --math-mode strict robot backends
```

`robot backends` reports the active route in `kernel_plan.math_mode`, and generation
receipts record it as well. Strict and fast requests use separate warm resident models;
a daemon refuses requests with a different arithmetic contract. The legacy developer
switch `FTTS_CANONICAL_NORM` still forces canonical arithmetic when present, including
when a fast mode was requested; the reported mode then remains `strict`.

Strict arithmetic retains the production sampler and its seed. Reproduction still
requires the same model artifact, engine build, ISA path, sampler version, and seed;
selecting a mode alone does not certify cross-platform audio identity.

### Stream a conversation safely

`ftts talk` keeps a warm model and accepts NDJSON operations on stdin. A first
`say` chunk with `continue:true` can hold an unfinished word until more text
arrives. `flush` also starts speech when the entire first chunk is withheld,
including CJK text without spaces; `cancel` discards that pending text even
before synthesis starts.

Use `ftts talk --icl` to use the transcript and reference codec tokens in a
QUALITY `.ftvoice` pack. Open the pack by path and send `say` chunks with
`continue:true`. Talk holds the first stable target tokens until the reference
transcript and target together cover the reference codec frames and their start
token. It then starts synthesis and accepts appends on the same utterance.
A short sentence can start immediately on `flush` or a final `say`.
The first explicit seed in a buffered prefix applies when it starts. A final
`say` can override it before synthesis starts. A refused operation preserves
the accepted text and seed. `cancel` discards pending text or stops further audio delivery.
With the flag enabled, `context_open.conditioning` reports `icl` or `xvector`. Without `--icl`, talk uses the speaker embedding from every pack.

The session retains at most **64 contexts**. Context and correlation identifiers
are limited to **256 UTF-8 bytes**, voice names or paths to **4096 bytes**, and a
text operation together with its saved suffix to **64 KiB**. Each wire frame is
limited to **1 MiB**. Initial text and continuations must also fit the engine's
token and memory admission limits, including already queued appends. A refused
operation preserves the previously accepted text so it can be flushed, cancelled,
or retried with a shorter chunk.

Cancellation receipts include only text that the generator accepted; queueing an
append alone does not add it to the spoken-prefix estimate. An unexpected engine
refusal fails the utterance explicitly, and a cancelled or failed turn cannot
leave an unfinished suffix attached to the next turn. The prefix remains an
estimate of consumed text, not a word-level alignment of the delivered audio.

Drain both the PCM channel and stdout events while the session runs. Output
writes, opening an audio pipe, and delivery fences have a **five-second stall
deadline**. An unconfirmed drain aborts the session with transport exit code `9`
instead of reporting settled delivery or starting another utterance. Restart the
process after a transport failure; an OS write already in progress may remain
blocked until the process exits. Idle input and model loading are not subject to
this output deadline. Event sequence numbers follow their order on stdout.

### Phone-ready G.711 audio

Render an IVR prompt directly to a phone-ready file, or stream the same format on
stdout while synthesis runs:

```bash
ftts say "Your appointment is confirmed." -o confirmation.ulaw
ftts say "Please hold." --format mulaw-8khz --stream raw > hold.ulaw 2> hold-events.ndjson
```

`.ulaw` and `.mulaw` select **mono 8 kHz G.711 mu-law** automatically. For raw
stdout, choose `--format mulaw-8khz`; the default remains `s16le` at 24 kHz.
The encoder writes and flushes **160-byte, 20 ms packets** through the same
output path for resident and in-process synthesis. File and stream mu-law bytes
are identical for the same native PCM, without WAV tail trimming or a system
encoder. An explicit format that contradicts the output extension is refused
before model loading. An extensionless file can use `--format mulaw-8khz`.

For a one-shot mu-law run, `audio_chunk` reports `format`, `sample_rate_hz:8000`,
`samples`, and `sample_index` alongside its byte range. `samples` counts valid
8 kHz samples, excluding any `0xff` silence padding in a short final packet.
`packet_frames` continues to describe the source codec packet size; each emitted
phone packet is 160 bytes regardless of that setting. `run_complete.samples`
and `duration_ms` use the output rate, while `audio_bytes` includes padding.
The `frames` count still refers to native 80 ms model frames. Interrupted or
failed runs retain bytes already written and discard pending filter state.
Raw mode keeps events on stderr and retains the five-second stalled-write
deadline; consumers must drain both pipes.

For a warm conversation session, select the same encoding at startup:

```bash
ftts talk --format mulaw-8khz --pcm-out call.ulaw
```

The separate audio channel carries the same mu-law packets. It also works on inherited fd 3
when `--pcm-out` is omitted. Send the usual `open` and `say` operations on stdin,
keep stdin open during the conversation, and drain stdout events alongside audio.
The stream is headerless: the caller supplies its phone transport's framing and
pacing. Pipes can split or combine writes, so readers should assemble 160 bytes
per packet. The default `--format s16le` remains mono 24 kHz PCM.

`session_start.pcm` declares the negotiated format:

```json
{"format":"mulaw-8khz","rate":8000,"channels":1,"packet_samples":160,"packet_bytes":160,"packet_ms":20}
```

Each mu-law `audio` event reports `bytes:160`, `samples:160`, and an utterance-local
`sample_index` at 8 kHz. Its `byte_offset` stays session-global. `frames` counts
**completed 80 ms model frames**, so the first four phone packets report
`0, 0, 0, 1`; `frame_index` identifies the model frame containing the packet's
first sample. On cancellation, `audio_ms` includes delivered partial model frames,
while `frames_delivered` counts only complete ones. The spoken-text estimate
remains an upper bound and includes the filter's lookahead into a later frame.

Conversion runs entirely in Rust after native codec decoding: a stateful
193-tap polyphase FIR decimates 24 kHz to 8 kHz, then G.711 companding produces
the bytes. Its 4 ms lookahead is compensated in the sample timeline; successful
completion flushes the delayed samples without extending the utterance. Errors
and cancellation discard pending conversion state. Twenty milliseconds describes
the packet's audio duration: the model still generates 80 ms frames, and packets
are delivered as available. This option does not change inference cadence or
promise a 20 ms response time.

Embedding callers can use `ftts_cli::telephony::MulawPacketSink` as a
`synth::PcmPacketSink`. Its blocking callback receives `(&[u8; 160], valid_samples)`,
provides backpressure, and can return an error to stop synthesis. Pass a fresh
adapter as `Some(&mut sink)` to `synth::synthesize`; successful synthesis finalizes
it automatically, and no whole-utterance PCM buffer is retained. For a custom
native PCM producer, `ftts_core::telephony::Mulaw8KhzEncoder` accepts arbitrary
chunk boundaries and exposes explicit `push`, `finish`, and `reset` operations.

To listen to the exact phone-channel bytes or prepare existing PCM for a matched
comparison, use the model-free converter:

```bash
ftts prepare-telephony reference.wav --ulaw-out reference.ulaw --wav-out reference-phone.wav
ftts prepare-telephony call.ulaw --input-format mulaw-8khz \
  --ulaw-out call-copy.ulaw --wav-out call-phone.wav
```

The default `pcm` input accepts PCM WAV or FLAC and uses the same band-limited
G.711 encoder. `--input-format mulaw-8khz` copies an existing capture exactly and
decodes its bytes to an 8 kHz PCM WAV; it does not run another lossy encoding
pass. Raw captures must contain complete 160-byte packets. They carry no valid
length metadata, so every captured byte, including trailing silence, becomes a
playback sample. For PCM input, the playback WAV excludes terminal packet
padding. Both output paths must be new files. One JSON receipt on stdout records
source and output SHA-256 hashes, the channel profile, packet count, valid sample
count, and padding count. No model, voice, or external audio encoder is needed.

The `telephony_mulaw_8khz` listening-panel instance compares both systems after
the same phone channel, using the existing naturalness and WER margins. See
[the telephony panel instructions](docs/CONFORMANCE_AND_LISTENING.md#telephony-output-profile).

### Give an explicit pronunciation

Use repeatable `--pronounce SURFACE=SPOKEN` rules with `--normalize locale-aware`
on `say`, `make-video`, or `talk`:

```bash
ftts --normalize locale-aware say "Our GPU supports CUDA." \
  --pronounce "GPU=gee pee you" --pronounce "CUDA=coo dah" -o explanation.wav
```

These are literal, case-sensitive spoken replacements. Surface keys match after Unicode
NFC normalization; the longest match at each position wins, and inserted spoken text is
never matched again. The rules apply only to the requested speech, including when using
an ICL voice, and leave the reference transcript untouched. They do not automatically
expand numbers, currencies, mathematics, or arbitrary locale conventions.

The CLI rejects duplicate surface keys and accepts at most 64 rules with 1,024 UTF-8 bytes
per surface/replacement. `say` and `make-video` bound both input and rewritten text to
1 MiB before synthesis; `--check` estimates admission using the same rewritten text.

For a conversation, configure the rules once when starting the session:

```bash
ftts --normalize locale-aware talk --pronounce "New York=new york" \
  --pronounce "GPU=gee pee you" --pcm-out conversation.pcm
```

Every utterance uses those rules. A phrase split across `continue:true` chunks is kept
until its pronunciation is unambiguous; `flush` or `continue:false` releases the remaining
text. With rules enabled, the session streams only at preserved ASCII-space boundaries.
Tabs, newlines, and text without such a boundary remain buffered until a safe space or
flush. The saved source text plus the new operation, and each rewritten chunk, are
bounded to 64 KiB. Refused text leaves the prior suffix intact for retry or cancellation.

Both file output and `ftts say --stream raw` use the warm resident engine with the same pronunciation rules. The CLI writes decoded packets through the selected WAV or G.711 encoder, or flushes native PCM to stdout during synthesis. A connection failure after delivery returns an error and preserves the audio already written. Interrupted WAV renders keep a playable partial WAV; mu-law renders keep the delivered byte prefix. Compressed output is encoded only after clean completion.
The rules apply to synthesized speech. `make-video --audio` uses existing audio.
Events report counts and rule names without logging the replacement text.

, `£`, or `€` amounts with up to two decimal places. Currency symbols determine dollars, pounds,
or euros; fractional amounts use cents or pence. An explicit `--pronounce` match
takes precedence, and its replacement stays literal even when it contains numbers.

The locale is independent of the target `--language` and applies to `say`, document
narration, and synthesized `make-video` audio. The default remains verbatim. Selecting
`locale-aware` without a text locale still applies only explicit pronunciation rules.
Unrecognized or ambiguous forms, including dates, times, hyphenated phone numbers,
versions with letters or multiple dots, scientific notation, leading-zero identifiers,
and malformed grouping, stay literal. An unmarked digit sequence is read as a cardinal;
use a pronunciation override for a phone number or ID that needs another reading. Numeric forms must
be complete whitespace-delimited tokens, optionally surrounded by punctuation.

Inline synthesis and the resident engine use the same locale and original text;
ICL reference transcripts remain verbatim. The existing output byte limits also apply
to expanded speech before model loading. Documents are normalized once before splitting,
so chunk boundaries cannot change an amount's reading. Detailed normalization changes
are available to library callers; robot events expose counts and rule names without text.

### Narrating a document

Use `--document` to render a chapter or other long UTF-8 input as a sequence of bounded
utterances into one audio file. The model loads once in the current process and the voice
conditioning is reused for every chunk:

```bash
ftts say --document --file chapter.txt --voice me.ftvoice -o chapter.wav
ftts say --document --file chapter.txt --chunk-chars 400 --check
cat chapter.txt | ftts say --document - --stream raw > chapter.pcm 2> chapter-events.ndjson
```

The default chunk limit is 500 Unicode characters; `--chunk-chars` accepts 32–4,000.
Splitting prefers paragraph and sentence boundaries, then whitespace, with a hard character
boundary when needed. Each chunk receives its own token and memory admission check, uses
the requested language and seed, and starts fresh generation and codec state. This makes
long inputs usable without retaining the document's waveform or a growing model context.
Prosody restarts at chunk boundaries; continuous long-form voice quality and drift have not
been listening-certified.

Document input and its normalized form are each bounded to 4 MiB, with at most 16,384
nonblank chunks. Pronunciation replacement runs once on the complete document before
splitting, preserving phrases that cross a proposed boundary and preventing repeated
replacement. `--check` reports the chunk count and estimated per-chunk admission without
loading model weights; actual tokenized, voice-conditioned admission remains authoritative.

WAV output applies the existing tail-noise rule independently at each completed utterance.
Raw PCM and native G.711 mu-law retain their normal streaming behavior, and compressed
containers are encoded only after every chunk completes cleanly. A failed, capped, or
cancelled chunk stops the document and preserves the audio already accepted by the sink;
later chunks are not synthesized. Cancellation during final conversion stops and reaps
the selected system encoder and keeps the synthesized staging WAV. Robot events identify
each `document_chunk_N/TOTAL` stage, and `--trace` records the document policy and aggregate counts without
storing the document text. The final completion receipt reports the actual file length.

### The enrollment passage

Any natural speech works, but a phonetically rich passage measurably beats casual filler; this is to voices what "the quick brown fox" is to fonts. The script below is the Speech Accent Archive's **"Please call Stella"** elicitation paragraph, which packs most English phonemes and the discriminative consonant clusters into four sentences, followed by the opening of the **Rainbow Passage** for connected, flowing prosody. The speaker encoder pools over the whole recording with no truncation, but the voice information it extracts saturates well before a minute, so the first few sentences already make a good clone and about thirty seconds of reading is the polished version:

> Please call Stella. Ask her to bring these things with her from the store: six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother Bob. We also need a small plastic snake and a big toy frog for the kids. She can scoop these things into three red bags, and we will go meet her Wednesday at the train station.
>
> When the sunlight strikes raindrops in the air, they act as a prism and form a rainbow. The rainbow is a division of white light into many beautiful colors.

Keep a note of exactly what you read: the higher-quality ICL cloning mode conditions on the reference audio *plus its verbatim transcript*:

```bash
ftts enroll my_recording.m4a --mode quality --transcript-file passage.txt -o me.ftvoice
ftts say --voice me.ftvoice "Hello from the in-context cloning path" hello.m4a
```

Enrollment defaults to a **private** voice pack: the speaker embedding and, for quality mode,
the transcript and reference codec tokens, with no recording embedded. Choose `--voice-pack portable`
to include the exact normalized reference as a lossless float WAV for future re-enrollment.
Choose `--voice-pack minimal --mode quick` for just the embedding plus consent/provenance;
minimal packs omit the transcript, codec tokens, recording, and signal diagnostics. QUALITY needs
ICL features, so `--mode quality --voice-pack minimal` is rejected before encoding.

For an enrollment-only installation, QUICK needs the speaker weights from the main
`.fttsq` or safetensors checkpoint. QUALITY also needs the speech encoder, either embedded
in the main `.fttsq`, in `speech_tokenizer/model.fttsq`, or in the original
`speech_tokenizer/model.safetensors`. You can leave the text tokenizer files out of an
enrollment-only installation.

### Canonical model bundles

You can package the main checkpoint and the speech codec into one portable artifact:

```bash
ftts convert /path/to/qwen-model --codec /path/to/qwen-model -o combined.fttsq
ftts say --model combined.fttsq --voice me.ftvoice "Hello" hello.wav
```

Keep `vocab.json`, `merges.txt`, and `tokenizer_config.json` beside the combined artifact
for synthesis. The codec decoder and reference-audio encoder occupy separate access-class
sections. Every codec weight and acoustic codebook keeps its original F32 bytes; this option
does not change the codec's precision. Both source checkpoints must match the pinned
revision, tensor inventory, and SHA-256 before conversion writes any payload.

To convert only the codec in an existing model directory:

```bash
ftts convert /path/to/qwen-model/speech_tokenizer --codec-only \
  -o /path/to/qwen-model/speech_tokenizer/model.fttsq
```

The CLI selects an embedded codec first, then the canonical codec sidecar, then the raw
safetensors sidecar. Combined artifacts share one verified mapping between the talker and
decoder. Existing installations and `ftts pull` continue to use the published model bundle.

Transcript checks run before the enrollment encoders. Explicit `--mode quality` requires a
nonempty, locally plausible transcript and warns when no recognizer checked it; correct a failed
transcript or choose `--mode quick` explicitly. AUTO selects ICL only when an optional
`--transcript-verifier /path/to/local-executable` confirms the text, otherwise it warns and uses
QUICK. The verifier receives bounded, versioned JSON and has a 30-second deadline; see
[the voice compiler contract](docs/VOICE_COMPILER_DESIGN.md#transcript-checks-and-the-local-verifier-contract)
for the interface and an adapter for independent ASR sidecars. No recognizer is bundled, and
`--force` cannot override a transcript mismatch.

To obtain the reference words from your local recognizer, use `--transcribe` with the same
companion interface. Its request carries an empty transcript, and its recognized words must
pass the confidence, duration and text checks before AUTO selects QUALITY. The accepted words
are stored verbatim in the pack. An explicit QUALITY request refuses failed recognition.

```bash
ftts enroll reference.wav -o me.ftvoice --transcribe \
  --transcript-verifier /path/to/local-recognizer --language english
```

The supplied sidecar adapter also supports this command when an independent ASR result already
exists at `reference.wav.asr.json`. Transcription requires a private or portable pack.

For a longer recording, select a cleaner excerpt and recognize its words in one enrollment:

```bash
ftts enroll recording.wav --select-segment --transcribe --mode quality \
  --transcript-verifier /path/to/local-recognizer -o me.ftvoice
```

The recognizer receives a private temporary WAV of the exact selected samples. The speaker
embedding and codec tokens use that same excerpt, while the pack retains the original source
hash and excerpt coordinates. The temporary WAV is removed after recognition, including failures
and timeouts. Use a recognizer that reads the supplied audio path; a precomputed transcript or ASR
sidecar for the entire recording cannot supply the words of an automatically selected excerpt.

With `--select-segment --transcribe`, AUTO and QUALITY try up to three signal-ranked
excerpts until recognition accepts one. Low confidence or rejected transcript content
can advance to the next excerpt. Helper failures, invalid response metadata, changed
source audio, cancellation and timeouts stop selection immediately. All attempts share
the enrollment time budget. If every excerpt is refused for its content, QUALITY
refuses enrollment; AUTO warns and uses the original highest-signal excerpt for QUICK,
without retaining rejected words. An explicit `--segment-rank` still selects exactly
that excerpt and never tries another rank.


A quality pack carries the reference's codec tokens and transcript, and synthesis continues from them the way the upstream model does — including priming the codec with the reference audio, so the voice's acoustic context carries into every utterance. That priming decodes the whole reference once per voice (seconds on Apple Silicon, tens of seconds on a small x86 VM); the result is cached under `~/.cache/franken_tts/voice-cache/` and reused bit-identically afterwards (`FTTS_VOICE_CACHE=0` turns the cache off). Both buffered and raw `ftts say` requests can reuse the resident model with quality packs. Requests larger than the resident protocol’s 1 MiB limit synthesize in-process. A listening-based comparison of ICL against x-vector cloning is still open.

### Compare reference excerpts by listening

```bash
ftts voice audition recording.wav --output-dir auditions --consent-attest
ftts say "Your own test sentence." --voice auditions/candidate-2.ftvoice -o chosen.wav
```

`voice audition` accepts local WAV/FLAC and offers up to three disjoint, signal-ranked
excerpts. It independently enrolls each candidate and synthesizes the same comparison
text with the same language and seed, reusing one loaded synthesis model. The default
probe is the existing fixed English passage. The selector preserves
clean takes up to six seconds long. It tries three-second excerpts when a shorter
take has severe clipping or every six-second window of a longer recording fails
the signal checks. Discovery falls back to the whole recording when no excerpt
qualifies. Each completed candidate produces
a QUICK `.ftvoice` pack by default and `candidate-N.audition.wav`; `auditions.json` records source hashes,
intervals, signal scores and artifact hashes. Listen to choose: signal scores are not a
calibrated identity or naturalness ranking, and speaker separation is not performed.

Use `--mode quality` to compare transcript-backed ICL voices instead. The local recognizer
must read the supplied candidate audio, because each excerpt needs its own matching words:

```bash
ftts voice audition recording.wav --output-dir quality-auditions --consent-attest \
  --mode quality --transcript-verifier /path/to/local-recognizer \
  --reference-language english
```

The recognizer receives a private temporary WAV of each exact decoded excerpt before cleanup.
The cleaned version of that same excerpt supplies both the speaker embedding and reference
codec tokens. QUALITY requires successful, sufficiently confident recognition for every
candidate, including any whole-recording controls; it never silently falls back to QUICK.
`--verifier-timeout-ms` bounds each helper invocation (30 seconds by default).
The schema v7 report records the conditioning mode and transcript verification evidence without
including transcript text. Private and portable quality packs retain the transcript and codec
tokens needed for ICL; the minimal profile and `--compare-mean` are unavailable in QUALITY mode.
`--reference-language` describes the reference speech and guides recognition. It does
not set the language of the generated comparison.

To compare candidates in the language and wording you intend to synthesize, supply
`--probe-text` and `--probe-language`:

```bash
ftts voice audition recording.wav --output-dir french-auditions --consent-attest \
  --probe-language french \
  --probe-text "La lumière du matin remplit la pièce. Pouvez-vous lire la phrase suivante ?"
```

The probe language accepts the same target-language names and aliases as `say`, including
`auto`. A non-English or automatic language choice requires explicit probe text; no text
is translated or inferred from the recording. Text is limited to 4096 UTF-8 bytes and
uses verbatim normalization, independently of global text-rewriting settings. Every
candidate, whole-recording control and optional mean speaks this same probe, including
when `--batch-size` is greater than one. Custom-probe reports use schema v9 and record
the text, canonical target language, seed, text hash and an identity bound to text and
language. Keep comparisons brief, particularly with identity scoring: the speaker
encoder's 30-second input limit still applies to generated audio.

On a host with room for several decoder states, add `--batch-size 3` to render up to
three candidate voices together. Each candidate keeps its own sampler and codec history.
The default batch size is one. If a group exceeds the engine's memory budget, choose
a smaller batch size.

Add `--score-identity` to compare each generated WAV with the voice that conditioned it.
The speaker encoder measures the cosine similarity between the complete PCM16 probe's
embedding and that candidate's reference embedding. The scored report (schema v3) lists
candidate IDs and cosine values in descending order under `identity_comparison.ranked_candidates`.
A larger value means the two embeddings are closer. Listen for resemblance, intelligibility
and naturalness when choosing your pack. Scoring adds one speaker-encoder pass per probe.

Add `--whole-recording-baseline` to hear the same probe from a pack enrolled in the selected mode
from each complete recording. If discovery already chose the entire recording, its
candidate doubles as the control. The schema v4 report maps each `source_id` to its
control candidate under `whole_recording_baselines`. With `--score-identity`, every
probe from that source is scored against the same whole-recording embedding. The
control uses the same cleanup, seed and synthesis settings as the excerpts.

To compare several takes against one common target, pass a separate WAV or FLAC
recording of the same speaker with `--identity-reference held-out.wav`. Choose a
consented take of up to 30 seconds, recorded independently of every conditioning
excerpt. This option enables scoring and measures every generated probe, including
whole-recording controls, against the same unprocessed reference embedding. The
schema v5 report records the held-out file's SHA-256 and decoded sample count.
Only candidate recordings are eligible for packing or reference export.

The command requires `--consent-attest` and a **new output directory whose parent already
exists**. It never overwrites a destination. The default private profile writes no source
recording; minimal QUICK packs retain only the embedding and consent/provenance, while
`--voice-pack portable` embeds each cleaned reference inside its pack.
`--export-references` explicitly adds lossless `candidate-N.reference.wav` files containing
the original decoded excerpts before cleanup. Probe text is recorded in `auditions.json`;
reference transcript text is retained only where the selected voice-pack profile requires it.

A cancelled, truncated or failed synthesis is an error. Artifacts already written are
retained, and `auditions.json` is published only after every candidate completes. Use a
new directory when retrying. Cleanup flags match enrollment: automatic neural denoising
when available, `--no-denoise` to disable it, `--denoise` for an explicit fallback, and
opt-in `--dereverb`.

To compare separate takes from the same speaker, pass two or three recordings in input order.

```bash
ftts voice audition studio.wav office.flac --output-dir takes --consent-attest
```

This selects one excerpt per take using the same signal scoring and whole-recording fallback.
Listen to `takes/candidate-1.audition.wav` for the studio take and
`takes/candidate-2.audition.wav` for the office take. Each has its own usable voice pack.
The multi-recording report links each candidate's interval to a numbered source with its
original file hash and decoded sample count. The consent attestation applies to every input.

Add `--compare-mean` to hear the same probe conditioned on the equal-weight mean of
the selected raw speaker vectors. Each recording contributes one excerpt, even when
you also request whole-recording controls. Listen to `mean.audition.wav` alongside
the individual probes. You can use `mean.spk` directly with `ftts say --voice`.
The schema v6 report links the mean to its individual candidate packs. With
`--identity-reference`, it also gives the mean's cosine score against the same
held-out take. Selection remains a listening decision.

## Robot mode

`ftts say --trace DIR` writes a separate `ftts.generation` schema-v1 receipt named
`RUN_ID.generation.json`. It records requested versus effective seed, production
sampling settings, loaded artifact and conditioning hashes, normalization summary,
fresh/continuation mode, frame ceiling and observed stop reason. It omits text,
reference transcripts and filesystem paths. This opt-in mode hashes the assets and
runs inline so a warm resident cannot hide older in-memory weights. The existing
robot NDJSON schema stays at v1. Failed preparation/cancellation does not produce a
completed receipt; use the terminal `run_error` event for those failures.

A frame ceiling is not end of speech. `say` preserves capped audio but exits 5 with
`run_error`; only an observed model EOS produces `run_complete`. EOS still does not
certify that every word was spoken correctly or that the voice is acceptable.
`--seed` controls production sampling now (default 0); reproducibility is scoped to
the same build, ISA, sampler version and seed.

`franken_tts` is built agent-first. `ftts robot schema` prints the NDJSON event schema; synthesis runs emit machine-readable events and exit with stable, documented codes, so orchestrators and coding agents can drive it without scraping human-facing text. Two subcommands report the kernel state of the machine they run on: `ftts robot selftest` executes the integer-overflow proof rows through every dispatchable kernel tier and reports per-row verdicts, and `ftts robot backends` lists available tiers, the dispatched route, detected ISA features, and the autotuned kernel plan.

## Architecture

```
text ──► 28-layer talker (runs once per 80 ms frame)
              │
              ▼
     5-layer code predictor ── runs 15× per frame
     (per-depth embeddings,    (autoregressive residual
      per-depth 2,048-way       -code microdecoder)
      heads)
              │
              ▼
       causal codec decoder ──► 24 kHz WAV
```

Workspace crates: `ftts-core` (engine), `ftts-model-qwen` (model graph), `ftts-kernels` (compute kernels), `ftts-artifacts` (weight/artifact handling), `ftts-conformance` (oracle parity suites), `ftts-cli` (the `ftts` binary).

### Render a manifest of different utterances

`ftts batch` loads the model once and writes a separate native 24 kHz mono WAV
for each job. A cohort may mix texts, voices, languages, and seeds; quality
`.ftvoice` packs retain their transcript-backed ICL conditioning. For example,
save this as `jobs.ndjson`:

```jsonl
{"id":"intro","text":"Welcome to the demonstration.","voice":"matt","seed":7}
{"id":"greeting","text":"Bonjour à toutes et à tous.","voice":"voices/narrator.ftvoice","language":"fr","seed":29}
```

```bash
ftts batch jobs.ndjson --output-dir rendered --check
ftts batch jobs.ndjson --output-dir rendered --batch-size 2 > batch-results.ndjson
ftts robot schema batch
```

The destination must be new and its parent must exist. Files are named
`000001.wav`, `000002.wav`, and so on in manifest order; the receipt maps each
filename to the job's `id`. Existing directories and files are never overwritten.
Relative voice paths use the process's working directory, just as `say --voice`
does. Omitted voices use `--voice`, then `FTTS_DEFAULT_VOICE`, the enrolled default,
and finally the built-in `matt` voice. Omitted languages use English; omitted seeds
use the global `--seed` or zero. Global normalization, packet, and math settings
apply to every job. This command loads its own model and does not use the resident
daemon.

The default batch size is one, which still avoids loading the model for every
utterance. Increase `--batch-size` up to 64 when memory permits: compatible rows
share talker, residual-decoder, and codec execution while preserving independent
state. Aggregate admission can reject an oversized cohort; choose a smaller batch
or an appropriate `FTTS_MEMORY_BUDGET_MB`. A higher batch size is not a guaranteed
speedup. The WAVs preserve every delivered sample after ordinary PCM16 conversion;
batch does not apply `say`'s optional file-tail processing.

Stdout carries only `contract: "batch"`, `schema_version: 1` NDJSON. Every job
receives its original zero-based index, ID, language, seed, output path, finalized
sample count, and `completed`, `truncated`, `cancelled`, or `error` status. Only
model end-of-speech counts as completion. Failed jobs retain any finalized partial
WAV, healthy peers continue, and the command exits with the first failed job's
exit code in manifest order. Ctrl-C cancels outstanding jobs. Finalization failure
is explicit as `wav_finalized: false`. On Unix, an unread output pipe times out
after five seconds without progress instead of trapping the process indefinitely.

The manifest is a local regular UTF-8 file, with one object per nonempty line.
`id` and `text` are required; `voice`, `language`, and `seed` are optional. Unknown
fields, duplicate IDs, invalid types, and blank text are rejected before any
output is created. IDs contain 1–64 ASCII letters, digits, hyphens, or underscores.
Limits are 4,096 jobs, 16 MiB per manifest, 512 KiB per JSON line, and 64 KiB of
decoded UTF-8 text per job. `--check` validates the manifest, normalization, and
destination without creating files or loading a model; it does not certify voice
availability, real token counts, aggregate memory admission, or audio quality.

### Streaming several requests from Rust

`TtsEngine::synthesize_prepared_codec_batch_to` connects shared model generation to
ready codec-packet cohorts. Prepare each request's text and generator,
then pair its `PreparedBatchRequest` with a `QwenStreamingDecoder` in a
`PreparedCodecBatchRequest`. Reuse the same resident model so compatible generators
can share execution; each decoder borrows the codec weights but keeps its own
causal history. For an ICL voice, configure the generator and decoder with the same
reference codes.

```rust
use ftts_core::{
    CodecDecoder, EngineError, FrameGenerator, GenerationError, PcmSynthesisResult,
    PreparedCodecBatchRequest, TtsEngine,
    audio::WavWriter, batching::BatchSchedulerConfig,
};

fn render_batch<G: FrameGenerator, D: CodecDecoder>(
    engine: &TtsEngine,
    requests: Vec<PreparedCodecBatchRequest<'_, G, D>>,
    outputs: &mut [WavWriter<std::fs::File>],
) -> Result<Vec<Result<PcmSynthesisResult, EngineError>>, EngineError> {
    engine.synthesize_prepared_codec_batch_to(
        requests,
        BatchSchedulerConfig::default(),
        |index, samples, _frames| {
            let output = outputs.get_mut(index)
                .ok_or_else(|| GenerationError::new("missing output for request"))?;
            output.write_samples(samples)
                .map_err(|error| GenerationError::new(error.to_string()))
        },
    )
}
```

Create each WAV writer at 24,000 Hz and finish it after the batch returns,
including writers with partial audio. Callbacks and results use the original
request index. Each row chooses its own packet size and cancellation token;
EOS or the frame cap flushes its final partial packet. A failed decoder, failed
output, cancelled request, or expired budget ends that row while healthy rows
continue. Check every returned result: reaching a frame cap is distinct from EOS.

The engine admits the aggregate memory reservation, including decoder-declared
cohort workspace, before prefill or decoder initialization and retains at most
one codec packet per request. Callbacks provide
blocking backpressure for the batch, so use a bounded transport that cooperates
with cancellation. Qwen visits matching codec stages across compatible ready
streams while preserving each stream's original packet shape and causal state.
It does not wait for matching packet sizes to form a cohort. Throughput still
depends on the model backend, hardware, and workload; no speedup is implied by
the API. Voice audition's `--batch-size` uses this same path.

For heterogeneous trait-object decoders, the existing
`TtsEngine::synthesize_prepared_pcm_batch_to` and `PreparedPcmBatchRequest` remain
available with serial codec dispatch. For a single request, use
`TtsEngine::synthesize_pcm_to` with the same decoder.

Qwen decoders from one `CodecCheckpoint` share the six immutable
transposed-convolution weight layouts. They are allocated lazily on first use;
each stream keeps its own causal history, and clones share the immutable layouts.
At the pinned model dimensions, a complete set occupies 106,872,832 bytes
(about 101.9 MiB), so four active streams share one set instead of four. This is a
layout-size calculation, not an RSS or throughput measurement. The loaded
checkpoint and live state clones retain the cache for warm reuse. Admission still
needs shared-weight reservations plus each stream's KV, history, and activation
storage.

### Reusing independently prepared requests

For repeated or preplanned utterances, the native adapter
`ftts_cli::synth::synthesize_prepared_xvector_requests_to` accepts
`PreparedXVectorBatchRequest` rows. Prepare each text with
`prepare_xvector_synthesis_with_policy` using the consuming engine's admission
policy, then give each row its own plan, speaker embedding, seed, cancellation
token, and packet size. Plans preserve their language, normalization, gathered text
embeddings, and shared prompt prefix. A `BatchSchedulerConfig` bounds the cohort
and admitted request count.

PCM callbacks and results use the original request index, including when another
row is rejected. Invalid speakers, mismatched model plans, invalid packet sizes,
and cancelled rows leave healthy peers runnable. Aggregate admission reserves the
actual private state of each request and shared weights once before model prefill;
unequal requests do not have to fit equal memory slices. Check each successful
result's stop reason: reaching a frame cap is distinct from EOS.

All plans must belong to the supplied loaded model. This adapter supports x-vector
conditioning. Use `synthesize_batch_to` for raw text and QUALITY/ICL voices, or the
lower-level typed PCM API for caller-configured generators and decoders. The existing
`synthesize_prepared_xvectors_to` remains the same-text, multiple-speaker adapter.

### Live PCM sessions with arrivals and text updates

`TtsEngine::live_pcm_session::<G, D>` creates a caller-driven
`LivePcmSession` that owns one engine lease. Admit a `LivePcmRequest` whenever
work arrives; each request owns its generator, decoder, cancellation token, text,
and packet size. All rows must use the same resident model, with independent
request state. Requests receive stable
`StreamId` values, and `step` advances ready generation and codec cohorts while
delivering PCM through an indexed callback. The session creates no worker threads.

Unlike a fixed batch, the session accepts arrivals after earlier requests have
started and releases completed requests' state immediately. Each step returns only
new `LivePcmCompletion` records, including accepted packet and sample counts on
failure. `cancel` retires one request immediately and returns its completion;
it does not cancel a token that another request might share.

For a `Continuation` request, use `append_text` and `finish_text` to supply
incremental text. Admission includes the active cohort, packet buffers, and declared
codec workspace before model work. An append that exceeds the memory budget leaves
the accepted text and queue unchanged, so callers can retry a smaller chunk. Partial
packets flush at text stalls and completion without padding. Time spent waiting for
text is excluded from the synthesis budget; active caller delays and callbacks count.

`step_live` can receive arrivals and controls from a bounded channel while applying
the configured initial cohort delay. The caller owns event-loop shutdown and
transport backpressure. A blocked callback blocks the session; cancellation must
remain cooperative. Check every completion's stop reason, including frame caps.
Resident and talk transports own their connection dispatch and delivery receipts.

### Native Qwen text continuations

`ftts_cli::synth::QwenLiveContext` connects a loaded Qwen model to this live scheduler.
Create a context from `&LoadedModel`, then call `context.session(&engine, config)`.
The returned `QwenLiveSession` accepts fresh complete requests through `admit` and
open text streams through `admit_continuation`, both using `BatchSynthesisRequest`
for the initial text, voice, target language, seed, cancellation token and packet size.
Different voices and text streams share one model owner while retaining independent
generation and codec state.

Drive `step` to deliver indexed PCM and collect retired requests. When more stable
text arrives, call `append_text(stream_id, text)`; call `finish_text(stream_id)` once
the final chunk has been accepted. The voice, target language and seed remain those
of the initial request. Appends use its captured normalization mode, explicit locale
and pronunciation lexicon, and successful appends contribute to the completion's
normalization summary.
`continuation_admission_plan` exposes the initial reservation before admission, including
ICL reference storage. The initial chunk must retain target tokens after normalization.
ICL continuations also require enough initial target tokens to fill the reference-aligned
prefill; callers retain shorter prefixes until more text arrives.

Supply complete stable clauses or token boundaries. Arbitrary LLM byte fragments need
buffering by the caller because a normalization rule, pronunciation match or tokenizer
token may cross a boundary. Accepted text is never retokenized, and exact whole-text
parity requires the concatenated token IDs to match. Byte-offset language spans are
refused for continuations rather than reused against unrelated later chunks. Each
initial or appended text buffer is limited to 65,536 UTF-8 bytes before and after
normalization; cumulative token and aggregate-memory admission remain authoritative.

Native normalization and tokenization happen before core append admission. For a row
waiting on text, that preparation time is part of the excluded waiting interval;
model projection and cold-row gathering are charged as active work. Cancellation is
checked before and after preparation.

Unknown, fresh, cancelled, failed and finished streams reject text controls before
tokenization. A resource refusal preserves the accepted prefix for a smaller retry.
The core's text-stall timeout can finish a stream, after which further appends are
refused. Cancellation or completion releases the stream's captured policy and state.

### Voice enrollment from Rust

With the default `ftts-core` runtime feature, `TtsEngine::enroll` returns a speaker
embedding and can also return frame-major ICL reference codes from the same mono
24 kHz PCM. Load the encoders and engine once, then reuse them across references.

```rust
use std::sync::Arc;
use ftts_core::{CancellationToken, EnrollmentRequest, EnrollmentResult, TtsEngine};
use ftts_model_qwen::enrollment::QwenEnrollmentEncoder;

fn enroll_reference(
    engine: &TtsEngine,
    encoder: Arc<QwenEnrollmentEncoder>,
    pcm: Vec<f32>,
) -> Result<EnrollmentResult, ftts_core::EngineError> {
    engine.enroll(
        EnrollmentRequest { pcm, sample_rate: 24_000, include_codec_codes: true },
        encoder,
        &CancellationToken::new(),
        &|_event| {},
    )
}
```

Create the encoder with `QwenEnrollmentEncoder::load_fttsq` for a canonical
speaker artifact or `QwenEnrollmentEncoder::load` for a raw checkpoint. Pass the
speech-tokenizer checkpoint as the second argument to enable codec codes.
For embedding-only enrollment, pass `None` and set `include_codec_codes` to
`false`. The caller handles decoding, resampling, cleanup, consent, transcript
verification and voice-pack storage.

The Qwen library adapter accepts up to 30 seconds per reference. The engine
checks the input and result payload against its memory budget before encoding.
Encoder weights and temporary activations require additional memory. Cancellation
and deadlines are checked between encoder stages. If either occurs during a
kernel, the worker keeps the engine's inference slot until it exits, and the
caller receives no partial features.

## Documentation

- [`docs/VOICE_COMPILER_DESIGN.md`](docs/VOICE_COMPILER_DESIGN.md) — how enrollment becomes a
  voice: the `.ftvoice` pack, its privacy profiles, and the derived `.ftvoice-cache`.
- [`docs/truth-pack/`](docs/truth-pack/) — pinned sources, oracle provenance, and the
  nondeterminism-floor measurements behind every conformance claim.

## Known limitations

- **Real time is load- and machine-dependent.** The default optimized route runs faster than real time on an unloaded Mac Mini M4 Pro; on the same machine saturated with concurrent build jobs it measured 0.66–1.05× real time. On x86 the codec is the bottleneck on small machines: a 4-vCPU cloud VM measured 0.52× real time. The f32 reference route (`FTTS_INT8=0`) runs 6–7× slower than real time by design.
- **The optimized default trades exactness for speed.** Kernel integer math is exactly proven, and the codec and SnakeBeta pieces pass objective spectral gates, but listening-based evaluation of the full sampled path is still open (DISC-003); `FTTS_INT8=0` restores the reference route.
- **Model load costs ~4 s before the first sample.** `ftts pull` ships pre-quantized weights as of v0.1.2, so this is artifact load rather than a quantization pass, but it is still paid once per process — short one-shot utterances are dominated by it.
- **The two biggest optimizations are not built yet.** The microdecoder's 5-layer body is re-read 15× per frame (~1.18 GB of the ~1.65 GB per-frame weight traffic), and neither planned fix has landed: the cache-resident MTP hot pack is designed but unimplemented, and FrankenMTP's drafter and block-verification primitives are in-tree without being wired into the generation path, so decode still runs all 15 steps sequentially.
- **Voice quality depends on the reference voice** you enroll.
- **EOS stop timing is sampling-dependent.** A text-proportional frame cap backstops it by default; set `FTTS_MAX_FRAMES` for an exact cap.
- **Compressed output needs a system encoder.** `.m4a`, `.mp3`, and `.flac` shell out to `afconvert`, `ffmpeg`, `lame`, or `flac`; `.wav` needs nothing.

## Responsible use

Voice cloning is dual-use. This project records consent attestation and provenance in voice packs, ships no audio-acquisition features, preserves any upstream watermarking, and treats identity claims as settled by blind listening, not embedding cosines. Clone voices you have the right to clone.

## About Contributions

*About Contributions:* Please don't take this the wrong way, but I do not accept outside contributions for any of my projects. I simply don't have the mental bandwidth to review anything, and it's my name on the thing, so I'm responsible for any problems it causes; thus, the risk-reward is highly asymmetric from my perspective. I'd also have to worry about other "stakeholders," which seems unwise for tools I mostly make for myself for free. Feel free to submit issues, and even PRs if you want to illustrate a proposed fix, but know I won't merge them directly. Instead, I'll have Claude or Codex review submissions via `gh` and independently decide whether and how to address them. Bug reports in particular are welcome. Sorry if this offends, but I want to avoid wasted time and hurt feelings. I understand this isn't in sync with the prevailing open-source ethos that seeks community contributions, but it's the only way I can move at this velocity and keep my sanity.

## License

Runtime code: MIT with an OpenAI/Anthropic rider (see [LICENSE](LICENSE)). Model weights: Apache-2.0 by Qwen; the Apache attribution text is embedded in the binary and preserved in converted artifacts.

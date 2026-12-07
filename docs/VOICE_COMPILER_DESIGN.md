# Voice Compiler Design

> Skeleton committed with bead `frankentts-p4-ftvoice-format-x0p`; finalized as the Phase-4 beads
> land (segment discovery, transcript verification, multi-reference policies fold their design
> records in here).

## What the voice compiler is

The pipeline that turns a recording a person had the right to provide into a reusable voice:
decode → diagnose → select mode → extract identity → package. Its outputs are two files with
opposite lifetimes:

| File | Lifetime | Contents | Deletable? |
|---|---|---|---|
| `.ftvoice` | permanent | embedding, consent, transcript + codec tokens, diagnostics, recipe, (optionally) reference audio | **no** — it IS the voice |
| `.ftvoice-cache` | disposable | prompt-header KV, primed codec state, keyed to one engine config | yes — re-derived from the pack |

## Format layer (`crates/ftts-artifacts/src/voice.rs`)

Both containers share the `.fttsq` philosophy at pocket scale: 8-byte magic, versioned header,
sorted-key JSON directory, absolute-offset sections each carrying its own SHA-256. Hardening is
identical: checked arithmetic against real buffer length, capped counts, non-overlapping ranges,
digest verification before any payload is exposed, named refusals everywhere.

Decisions worth remembering:

- **No timestamps anywhere.** Byte-idempotence ("same input → identical pack") is a metamorphic
  gate, not a nicety; wall-clock data would break it. Provenance identifies software versions and
  content hashes instead.
- **Privacy profiles are enforced at READ time** (`FtVoiceError::ProfileViolation`). A file
  claiming `private` that carries embedded audio is refused as a lie about itself; writer-side
  checks mirror this so a lie cannot be serialized either.
- **Consent is inspectable, not hidden**: `attested: false` parses fine so tooling can show what a
  pack claims; synthesis-time behavior around unattested packs belongs to the enrollment bead.
- **Cache keys digest every component OQ-10 §5.1 names** — including `language_id` and
  `speaker_embed`, which sit *inside* the cached header positions and are easy to mistake for
  runtime options. A cache whose stored key digest disagrees with its own components is refused.
- **x-vector profiles get NO prefix-KV section** — the maximal target-independent prefix there is
  the 7–9-position header; the embedding is the reusable artifact (OQ-10 §5.1 verdict).

### Enrollment privacy and reference preservation

`ftts enroll --voice-pack private` is the default. Conditioning mode and privacy are independent:
a private QUALITY pack keeps its transcript and codec tokens for ICL, but never embeds a recording.
`--voice-pack portable` explicitly opts into storing the normalized, cleaned mono 24 kHz reference
used by both enrollment encoders. The embedded recording is an IEEE-float WAV: every `f32` sample
is preserved exactly, without the rounding and clipping of the 16-bit playback encoder.

`--voice-pack minimal` retains the speaker embedding and mandatory consent/provenance. It omits
the transcript, codec tokens, reference audio, speech regions, signal diagnostics, and preprocessing
recipe. AUTO therefore selects QUICK before running a codec encoder. Explicit QUALITY plus minimal
is an error: use private for ICL without embedded audio, or explicitly choose QUICK for minimal.
All three profile outputs round-trip through the existing reader-side privacy checks.

## ICL synthesis primes the codec with the reference (codec spec §5.3)

Upstream ICL decodes `reference ++ generated` codes as one sequence and cuts the reference's
samples, so generated audio inherits a codec state conditioned on the reference voice (the codec
transformer's information horizon is 568 frames). `ftts say --voice quality.ftvoice` reproduces
that exactly: the codec worker primes its streaming state with the pack's codec codes
(`CodecStreamingState::prime_reference`) before decoding generated frames — on this strictly causal
decoder, priming then pushing equals the concatenated decode's tail bit for bit
(`ftts-conformance/tests/icl_prefix_decode.rs`). Priming runs on the codec worker, overlapping the
talker prefill.

Priming decodes the whole reference — the dominant ICL time-to-first-audio term on hosts where the
codec is slow (≈37 s for a 17 s reference on a 4-vCPU x86 VM). It depends only on the reference
codes, the codec weights, and the codec's numerics route, so the primed state is kept as a
`.ftvoice-cache` blob, `codec_primed_state` (`CodecStreamingState::save`/`restore`: every retained
history, the transformer KV windows, the frame counter, f32 as exact bits), under
`~/.cache/franken_tts/voice-cache/<cache_key>.ftvoice-cache`, written atomically with owner-only
permissions. The key digests the reference codes, a **numerics fingerprint** (the PCM of a fixed
one-frame probe decoded from a fresh state, which moves with the weights and with every route, env,
and platform choice that affects codec arithmetic), the engine version, and a state-format ABI. A
restore is bit-identical to fresh priming (pinned at unit level and on real weights), so the cache
changes time, never audio; any miss, mismatch, or refused blob falls back to priming. Measured on
that VM: TTFA 40.3 s cold → 7.2 s warm, WAV byte-identical. `FTTS_VOICE_CACHE=0` disables it.

## Enrollment modes (bead `frankentts-p4-enrollment-en6`)

QUALITY / QUICK / AUTO are never presented as interchangeable equals:

- **QUALITY** — transcript-backed ICL with a transcript that passes the available checks.
  Without a verifier this is an explicit choice to trust manually checked text, accompanied by a
  warning that local checks cannot confirm spoken words. Missing or rejected text refuses QUALITY;
  it never silently changes the requested conditioning mode.
- **QUICK** — x-vector only; upstream documents possible quality reduction and the CLI says so.
- **AUTO** — ICL when independent recognition supports supplied text, or explicitly requested
  transcription passes the local and confidence checks; otherwise x-vector WITH A LOUD WARNING.
  Plausible manually supplied text alone is not recognition evidence.

Warnings are loud because continuation-style cloners reproduce prompt-recording defects — the user
is told before they hear it. Transcript refusal uses exit 8 and asks the caller to correct the text
or explicitly choose QUICK. `--force` applies only to audio-usability checks, never transcript
rejection. QUICK and minimal packs never read unused transcript files or run a verifier.

### Enrollment work budget and cancellation

`FTTS_STAGE_BUDGET_ENROLL_MS` bounds native enrollment work, with a default of **30,000 ms**
in both debug and release builds. A positive integer overrides that default; invalid or zero
values keep it. Raise the limit for longer references or slower encoders:

```bash
FTTS_STAGE_BUDGET_ENROLL_MS=120000 ftts enroll reference.wav \
  --mode quality --transcribe --transcript-verifier /path/to/recognizer \
  --consent-attest -o speaker.ftvoice
```

`ftts enroll` uses one active-work clock across source reading and selection, diagnostics,
recognition, cleanup, speaker and codec encoding, pack construction, and publication. Time spent
answering the explicit consent or overwrite question is excluded; finishing a stage does not
reset the budget. Checkpoints surround CPU stages and run inside the existing encoder stage
boundaries. File operations and individual kernels are cooperative boundaries: they are not
forcibly interrupted, but an expired result is refused when control returns.

The verifier's own `--verifier-timeout-ms` limit remains independent (30,000 ms by default).
Whichever applicable limit expires first stops the direct helper and releases any private
excerpt. A shorter verifier failure can still trigger the ordinary AUTO-mode warning and QUICK
fallback. Exhausting the enrollment budget instead returns **exit 5**, before AUTO can select a
fallback or load another encoder. It never authorizes a QUICK downgrade, and `--force` cannot
bypass it. User cancellation returns **exit 6**, including when both conditions have occurred.
Timing out does not mark the user's cancellation token as cancelled.

The same checkpoint runs after staging and immediately before the atomic publication step.
An expired budget detected there leaves an existing voice untouched. If an explicit replacement
already completed its backup, that backup is retained; an expired run does not rename its new
voice over the destination. Once publication succeeds, printing the completion message does
not retroactively invalidate the completed voice.

For `ftts voice audition`, each source gets a separate budget for reading, hashing and discovering
excerpts, including a separately supplied identity reference. In a QUALITY audition with two or
three sources, that same source clock also covers every attempted excerpt's recognition and any
explicit whole-recording control's recognition. Trying another excerpt never resets the clock.
All sources must pass this preflight before either encoder loads. Each accepted candidate then
gets a fresh preparation budget for diagnostics, cleanup, both encoders and construction of its
voice pack. In QUICK and single-source QUALITY auditions, recognition remains within the
candidate's preparation budget. Held-out identity encoding and each generated-probe identity
measurement also get separate feature-extraction budgets. A timeout stops the run without a
completion manifest or a QUICK downgrade. Probe generation uses the synthesis budget; waiting
for other candidates or generating their probes does not consume a prepared voice's enrollment
budget. The default 30 seconds applies to each of these scopes, not to the entire audition.

## Transcript checks and the local verifier contract

`ftts-core::transcript::assess_transcript` runs before speaker/codec inference. Local checks detect
missing text, gross duration mismatch against VAD speech time, and repeated long passages. They
are input screening, not proof of what a recording says. Comparison-only normalization uses Unicode
NFKC, case and punctuation folding, and character units for unspaced CJK; ICL retains the original
transcript unchanged.

`ftts enroll --transcribe --transcript-verifier /path/to/recognizer` obtains the words from the
selected local recognizer. This supports AUTO and QUALITY with private or portable packs. It
conflicts with supplied transcript text/files. Add `--select-segment` to recognize only the chosen
excerpt from a longer recording and use that same excerpt for speaker and codec encoding. The
returned words are kept verbatim in an accepted QUALITY pack, including case, punctuation and
whitespace. Automatic selection still conflicts with manually supplied whole-recording transcripts.

Transcription uses the same size, duration, repetition and confidence limits. The assessment
records `external_transcription` and leaves its comparison field empty. A supplied transcript
checked against recognition records `external_recognition` and includes the comparison. Failed
transcription makes AUTO warn and choose QUICK; explicit QUALITY refuses before encoder work.
`--force` cannot bypass a failed transcription. The recognizer is responsible for obtaining its
response from the source audio.

An explicitly selected `--transcript-verifier /path/to/executable` receives **one JSON object plus
newline on stdin**, returns **one JSON object on stdout**, then exits. The executable is launched
directly without a shell or extra arguments. A wrapper can supply a recognizer's configuration.
`ftts` sends nothing to a service: the companion is caller-selected local code.

Request version 1:

```json
{
  "schema_version": 1,
  "audio_path": "/absolute/path/reference.wav",
  "sample_rate_hz": 24000,
  "sample_count": 72000,
  "transcript": "Please call Stella.",
  "language": null
}
```

The path normally names the original container; rate/count describe its decoded mono enrollment
audio before cleanup. With `--select-segment --transcribe`, a selected excerpt instead supplies a
private temporary mono 24 kHz IEEE-float WAV containing exactly the selected samples, without
quantization or cleanup. Its count describes that excerpt, and the helper must recognize this
path rather than the original source. The file is bounded to twelve seconds (discovery currently
selects six or three), hashed before and after the helper, and removed after success, error or
timeout. The original container is also checked for changes, and the voice pack retains its hash
and source-timeline excerpt coordinates. When discovery uses the complete recording, the original
path protocol applies. `language` carries the enrollment's language hint, or null for auto detection.

With `--transcribe`, the v1 request carries `"transcript": ""`. The companion recognizes the source
without a supplied transcript to compare. The response uses the same schema below. Existing
verification requests continue to carry the manually supplied text.

Response version 1:

```json
{
  "schema_version": 1,
  "recognized_transcript": "Please call Stella.",
  "confidence": 0.97,
  "alignment_confidence": 0.95
}
```

`alignment_confidence` may be omitted; no alignment evidence is then claimed. Both confidence values
must be finite and within [0, 1]. Unknown fields, wrong versions, invalid JSON, failed processes,
and unavailable helpers all fail verification. Confidence belongs to the recognizer; it is not an
identity or naturalness score.

Policy requires recognition confidence ≥0.8, provided alignment confidence ≥0.8, normalized edit
distance ≤0.1, and no contiguous omitted/added passage longer than two comparison units. Local
duration screening uses the broad 0.25–20 units per voiced second. These named thresholds are
**conservative screening policies, not calibrated quality-equivalence bounds**. High-confidence
exact recognition can substantiate intentional repetition that local checks would flag. Recognizers
can be wrong; inspect rejected text instead of widening thresholds to force acceptance.

Each supplied/recognized transcript is capped at 64 KiB and 2,048 comparison units. Edit comparison
uses two bounded rows. Transport caps are 512 KiB request, 256 KiB stdout, 16 KiB stderr, and a
30-second deadline (`--verifier-timeout-ms`, 1–300000). The deadline includes blocked input, output
collection and process exit; failure kills/reaps the direct helper. Helpers own their subprocesses
and must not leave inherited pipes open; this is not process-tree containment. The adapter stages
no transcript to disk. Only explicitly selected excerpts need the private temporary recording
described above; ordinary transcription and verification open the original file.

### Reference companion for precomputed recognition

`scripts/transcript_verifier.py` consumes an **independently generated** ASR sidecar at
`<audio_path>.asr.json`. It is not an ASR model and never echoes the request transcript as recognition.
The sidecar contains `audio_sha256`, `recognized_transcript`, `confidence`, and optional
`alignment_confidence`; the hash must match the exact source recording. `--recognition-json PATH`
selects a different sidecar when used through a wrapper. Normal verification only reads its inputs
and emits the response. `--self-test` exercises the protocol without neural weights.

A sidecar for the entire original recording cannot transcribe a selected excerpt. For
`--select-segment --transcribe`, use a recognizer that opens the supplied temporary WAV. The sidecar
adapter will reject a missing excerpt sidecar or a source hash that does not match that WAV; it
does not fall back to the original recording's words.

```bash
ftts enroll reference.wav -o voice.ftvoice --mode auto \
  --transcript-file reference.txt \
  --transcript-verifier ./scripts/transcript_verifier.py

# Adopt independently recognized words from the source-bound ASR sidecar.
ftts enroll reference.wav -o voice.ftvoice --mode auto --transcribe \
  --transcript-verifier ./scripts/transcript_verifier.py
```

The seeded-defect, subprocess deadline/failure, and AUTO/QUALITY integration tests establish
screening and fallback behavior. They do not establish audible clone quality; that still requires
the enrollment campaign's oracle and listening evidence.

## Selecting a reference excerpt

`ftts voice segments recording.wav` previews candidates without loading weights.
`ftts enroll recording.wav --select-segment --mode quick -o speaker.ftvoice`
uses the first candidate for diagnostics, cleanup, embedding extraction and, for a
portable pack, embedded audio. The SHA-256 identifies the original file. Private and
portable recipes retain the chosen source interval followed by up to two disjoint
alternatives, also printed by `ftts voice inspect`. Coordinates are exclusive-end
sample ranges on the decoded mono 24 kHz source timeline. The ordinary speech
activity regions remain relative to the enrolled audio. Minimal packs omit the recipe.

For QUALITY conditioning from a longer recording, recognize the selected excerpt directly:

```bash
ftts enroll recording.wav --select-segment --transcribe --mode quality \
  --transcript-verifier /path/to/local-recognizer -o speaker.ftvoice
```

The recognizer hears exactly the excerpt whose cleaned PCM supplies the speaker embedding and
codec tokens. Automatic `--select-segment --transcribe` tries the existing signal-ranked
candidates in order, at most three. A successful helper response whose transcript content
fails screening permits another excerpt; the first recognition-backed candidate supplies
both encoders and the exact accepted transcript. Helper/protocol errors, invalid metadata,
changed source or staged audio, cancellation and deadline expiry stop selection immediately,
including in AUTO. Every attempt shares the original enrollment clock. No encoder is loaded
during selection. If all candidate transcripts fail content screening, QUALITY refuses;
AUTO warns and keeps the original top signal candidate for QUICK, without rejected words.
When a lower-ranked excerpt wins, the private/portable recipe records only that chosen
interval, following the exact-rank recipe convention; safe progress messages identify the
refused ranks. The first-rank success retains the existing ranked alternatives.

To pair manually checked or corrected words with a particular
excerpt, choose its one-based position from `ftts voice segments` on the same source:

```bash
ftts voice segments recording.wav
ftts enroll recording.wav --segment-rank 2 --mode quality \
  --transcript-file second-excerpt.txt -o speaker.ftvoice
```

The text must cover exactly that excerpt. An optional `--transcript-verifier` receives
a private WAV containing only the selected interval. AUTO applies the ordinary recognition
requirement. Explicit QUALITY accepts locally screened manual text with the usual warning.
Private and portable packs record the chosen interval on the original source timeline.
Explicit rank selection never retries a different excerpt.
An unavailable rank fails before encoder work. Omit the selection flags to enroll a
whole-file reference with its matching transcript.

A matching SubRip transcript can supply both the excerpt boundaries and the spoken words:

```bash
ftts voice segments recording.wav --reference-srt recording.srt
ftts enroll recording.wav --reference-srt recording.srt --segment-rank 2 \
  --mode quality --consent-attest -o speaker.ftvoice
```

Use a UTF-8 SRT file (up to 2 MiB) whose timestamps refer to the same recording.
Give each cue a numeric index, a `HH:MM:SS,mmm --> HH:MM:SS,mmm` interval, and its
spoken text. Cues must be ordered, disjoint, and inside the audio. Basic bold,
italic, and underline formatting is stripped. Include only the speaker's words.
Adjacent cues separated by at most one second are grouped toward six seconds.
Eligible passages span 3–12 seconds and keep whole cues. The selector ranks up to
three disjoint passages using the usual signal criteria and checks their text against
detected speech duration. The preview includes the words and sample interval for each.
If no passage qualifies, enrollment stops. Omitting `--segment-rank` chooses the first.
The selected words and audio enter the same QUALITY transcript checks as a manual
transcript. To use AUTO with ICL conditioning, also supply a local `--transcript-verifier`.

The selector scans six-second windows on a three-second hop and includes the final
window at the end of the file. If none qualifies in a recording longer than six seconds,
it tries three-second windows. A rolling count chooses the least-clipped start within
each 1.5-second interval so a short take can start between grid points. Both passes
require two seconds of detected activity and exclude windows with at least 2% samples at the clipping rail. Remaining windows
are ranked by active duration, clipping, estimated SNR, sustained tonality, and
reverberation, with earlier windows winning tied scores. The score (0–10,000) ranks
signal properties only. `ftts voice audition` can render the candidates for comparison.
Speaker separation and calibration against listener preferences remain open. Short inputs and
recordings with no eligible window use the existing whole-recording path and its diagnostics;
with `--transcribe`, the recognizer then sees that complete recording.

## Transcript-backed QUALITY auditions

`ftts voice audition --mode quality --transcript-verifier /path/to/recognizer`
enrolls and renders each candidate as an independent ICL voice. QUICK remains the default.
Recognition is bound to a private temporary WAV of the exact candidate interval before cleanup;
the returned audio hash and sample rate must match that WAV. The transcript must pass the
ordinary recognition confidence and local screening checks. A single-source audition recognizes
each offered excerpt independently. With two or three source recordings, QUALITY tries up to
the existing three signal-ranked excerpts from each source and retains the first one supported
by recognition. Low confidence, empty or implausible recognized text, and unusable reference
signal can reject an excerpt and allow the next ranked excerpt to be tried. This is bounded
reference selection, not a claim that signal rank predicts synthesized voice quality.

An unavailable helper, malformed response, invalid confidence metadata, helper timeout, changed
source or staged WAV, I/O error, cancellation or enrollment deadline stops selection immediately.
These are not treated as weak transcripts. Exhausting all ranked excerpts for any source refuses
the whole audition before loading speaker or codec encoders; it never substitutes QUICK
conditioning. Every attempt for a source shares the source enrollment clock described above.
The selected clip's exact PCM, transcript, hash and original source interval stay together through
enrollment. Candidate IDs remain in source-input order even when the second or third signal-ranked
excerpt wins. Only bounded selected clips are retained while the remaining sources are checked.

Whole-recording controls remain explicit, separately recognized comparisons. A control cannot
rescue a source whose ranked excerpts all failed. When the selected excerpt already is the full
recording, that one candidate serves both roles. Controls and selected clips follow the speech
encoder's 30-second reference limit; a longer control is refused before encoder work.

Each candidate's cleaned PCM supplies both its speaker embedding and codec tokens. A single
speech encoder is reused for enrollment and released before loading the synthesis model.
The heterogeneous batch synthesis path preserves each candidate's own transcript, codec prompt,
speaker vector and seed. `--batch-size` remains an explicit memory/parallelism choice; it is not
a quality setting. The default probe is English/verbatim. `--probe-text` and
`--probe-language` choose one shared comparison for all candidates, controls and any QUICK
mean. Probe language controls the target prompt and is independent of `--reference-language`.
Non-English or `auto` probe language requires explicit text, bounded at 4096 UTF-8 bytes
before reading recordings or loading models. The text is never translated and retains
verbatim normalization regardless of global normalization settings. A custom probe uses
manifest schema v9, with its text, canonical language, seed, text SHA-256 and a stable probe
identity bound to text/language. Identity scoring still requires a generated reference
within the speaker encoder's 30-second input limit. A complete-EOS requirement applies to
custom probes just as it does to the default; a truncated passage is not a completed audition.

Private and portable packs retain the ICL transcript and tokens; only portable packs embed the
cleaned reference audio. The schema-v7 single-source QUALITY manifest records the selected mode,
prompt dimensions, and hashes/confidence from transcript verification without including the
words. Multi-source QUALITY uses schema v8 and adds `source_selections`: the original signal
rank, source interval, outcome and safe refusal reason for each attempted alternative, plus
transcript and exact staged-reference hashes when recognition returned a valid response. It
contains no rejected or accepted transcript text and does not export rejected source clips.
Minimal packs cannot retain an ICL prompt and are refused. `--compare-mean` remains QUICK-only
because an average speaker vector does not define a matching reference transcript and codec
prompt. QUICK selection and filenames are unchanged. Default-probe report versions remain
unchanged; schema v9 preserves all applicable selection, control and scoring evidence.

Enrollment and auditions propagate cancellation through the local recognizer and encoder
checkpoints. The recognizer's direct child is killed and reaped on cancellation. Voice-pack
publication checks cancellation after synced staging and immediately before its atomic commit
point; replacement also preserves any already completed backup. This is cooperative
cancellation: an in-progress filesystem operation or interactive prompt must return before its
next checkpoint can run.

## Cache-key tuple

`{voice_recipe_hash, model_hash, prompt_builder_version, streaming_mode, quant_recipe, math_mode,
engine_abi}` from plan §6.7 plus `(language_id, speaker_embed, ref_transcript_tokens,
ref_codec_codes)` from OQ-10 §5.1. Every component invalidates; tested exhaustively in
`voice.rs`.

## Open design records (fold in as beads land)

- Segment discovery + audition ranking + loss model (`frankentts-p4-segment-discovery-qjc`)
- Multi-reference policies
- Runtime prefix-KV capture and admission integration (`frankentts-k-voice-cache-i4t`)

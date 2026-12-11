# FrankenTTS for iOS

The website playground as a native SwiftUI app: download the model once, pick or clone a
voice, synthesize on device, listen, share. Design and constraints are in
[`docs/IOS_APP_PLAN.md`](../docs/IOS_APP_PLAN.md).

The utterance's **Speech language** menu supports English (the default), Chinese,
German, Italian, Portuguese, Spanish, Japanese, Korean, French, Russian, and
**Automatic** language inference. The choice conditions the generated speech; it
does not translate the text or change the reference voice's language metadata.
Long utterances keep the choice captured when synthesis starts, and Voice Lab
comparisons use the same language for every candidate.

The voice library's **Import a .ftvoice or .spk file** action accepts native CLI voice
packs and browser-exported speaker vectors without loading the model. Imported
quality packs retain their reference transcript and codec frames for ordinary
synthesis, Voice Lab comparisons, and profiling. Saving, renaming, and reopening
the app preserve the complete pack; re-recording a voice replaces its conditioning.

Quick recordings also save a private `.ftvoice` now. Confirm permission before
recording; that captured confirmation, the engine identity, input sample count,
and SHA-256 of the selected mono 24 kHz PCM are saved with the voiceprint. The hash
identifies the supplied little-endian float samples before native cleanup, not a
WAV container. No recording is embedded. These voices can use the same Private,
Minimal and Original exports as imported packs, including after restarting the app.
Existing `.spk` imports remain legacy vectors and do not acquire a new consent record.

In the voice card share sheet, choose **Private** to keep available transcript-backed
conditioning and omit all reference recordings, including those in multi-reference
packs. **Minimal** keeps each voiceprint, consent and provenance. **Original** shares
the exact saved file, including any recordings it contains. The picture card carries
the voiceprint only. Every pack export works with the model unloaded.

## Stop voice enrollment

After recording a Quick voice, choose **Stop processing** to cancel preparation,
model loading or speaker encoding. Cancellation preserves the saved voice being
replaced and never publishes a partial voiceprint. The enrollment sheet stays open
so you can start another recording.

Cancellation is cooperative: a running cleanup operation or encoder kernel finishes
before the next checkpoint. The engine remains owned until that call returns, and
any pending memory-pressure unload waits for enrollment to finish. Leaving the Quick
enrollment sheet also cancels its work. Transcript-reference enrollment retains its
existing Stop control and cancellation handle.

## Listen while generating

Enable **Listen while generating** before synthesis to hear decoded audio as soon as the
first packet arrives. The player holds at most two seconds of queued audio and applies
backpressure when generation is faster than playback. Long utterances retain their pauses,
selected language, and complete imported voice conditioning across text chunks.

Live mode plays raw engine output and skips the final denoising and mastering pass. The
completed recording uses those same samples, so replay and exports match the live speech.
The app waits for playback to finish before adding the completed recording to history;
Stop cancels generation and playback without saving an incomplete recording. Interrupted
or stalled audio output releases the generator and reports an error.

Completed-audio synthesis remains the default. Live delivery timings do not recalibrate
its synthesis-time estimates because audio-device backpressure changes the elapsed time.

## Building

```bash
# 1. Build the Rust engine for device + simulator and assemble FttsCore.xcframework
ios/build-rust.sh

# 2. Generate the Xcode project (only needed after project.yml changes)
cd ios && xcodegen generate

# 3. Build/run
xcodebuild -project FrankenTTS.xcodeproj -scheme FrankenTTS \
  -destination "generic/platform=iOS Simulator" CODE_SIGNING_ALLOWED=NO build
# or open FrankenTTS.xcodeproj in Xcode and run on a device/simulator.
```

Requirements: Xcode with the iOS platform installed, `xcodegen` (brew), and the
`aarch64-apple-ios` / `aarch64-apple-ios-sim` Rust targets (the script adds them).
Simulator builds are arm64-only (Apple Silicon hosts); an Intel host would need the
`x86_64-apple-ios` Rust target added to `build-rust.sh`.

## Notes

- `FttsCore.xcframework` and `FrankenTTS.xcodeproj` are generated; only `project.yml`,
  `build-rust.sh`, and `Sources/` are source.
- Running with the real model needs ~2 GB free on the device and, in practice, an
  8 GB-RAM iPhone; the app warns below 6 GB. The entitlements file requests the
  increased-memory limit, which requires that capability on your signing profile for
  device runs (delete the entitlement to run without it; synthesis then risks jetsam).
- Real-time factor on A18-class hardware is unmeasured; the app shows the measured
  figure after each run and claims nothing else.
- Shares export as M4A by default (AAC, an order of magnitude smaller than WAV) and as
  a branded MP4 video rendered by the same Rust code behind `ftts make-video`, encoded
  by the phone's hardware H.264/AAC encoders.
- Enrolled voices export as "voice cards": the picture's emerald mosaic IS the
  1,024-float voiceprint, encoded at 2 bits per cell across a 144×144 grid with
  QR-style finder patterns, calibration strips, and interleaved Reed-Solomon (255,223).
  The decoder self-registers from the finder patterns, so recompressed JPEGs and
  screenshots from any size of phone import cleanly; a lossless PNG chunk in the same
  file is used first when the bytes survive intact. Codec lives in
  `Sources/VoiceCode.swift`, card assembly and import in `Sources/VoicePrintCard.swift`.

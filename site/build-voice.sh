#!/usr/bin/env bash
# Build the independent artifact converter without compiling the inference model.
# Uses the same serial flags as build.sh so both builds can reuse cached dependencies.
set -euo pipefail
cd "$(dirname "$0")/.."

TARGET_DIR="${CARGO_TARGET_DIR:-target}"
VOICE_OUT_DIR="${FTTS_VOICE_WASM_OUT_DIR:-site/pkg-voice}"
RUSTFLAGS="-C target-feature=+simd128 \
  -C link-arg=--max-memory=4294967296" \
  cargo build --locked -p ftts-voice-wasm --target wasm32-unknown-unknown --release

wasm-bindgen "$TARGET_DIR/wasm32-unknown-unknown/release/ftts_voice_wasm.wasm" \
  --out-dir "$VOICE_OUT_DIR" --out-name ftts_voice_wasm --typescript --target web

for asset in ftts_voice_wasm.js ftts_voice_wasm_bg.wasm ftts_voice_wasm.d.ts; do
  if [[ ! -s "$VOICE_OUT_DIR/$asset" ]]; then
    echo "ERROR: missing required voice converter asset: $VOICE_OUT_DIR/$asset" >&2
    exit 1
  fi
done
echo "voice artifact converter ready in $VOICE_OUT_DIR"

#!/usr/bin/env bash
# Build the Rust training kernel for wasm32 and copy the cdylib to web/public/.
set -euo pipefail

export PATH="$HOME/.cargo/bin:$PATH"
# f32x4 SIMD inner loops (wasm simd128).
export RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+simd128"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MANIFEST="$ROOT/wasm/Cargo.toml"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/wasm/target}"
OUT_DIR="$ROOT/web/public"
OUT_FILE="$OUT_DIR/dect_wasm.wasm"

cargo build --release --manifest-path "$MANIFEST" --target wasm32-unknown-unknown

SRC="$TARGET_DIR/wasm32-unknown-unknown/release/dect_wasm.wasm"
if [ ! -f "$SRC" ]; then
  SRC="$TARGET_DIR/wasm32-unknown-unknown/release/libdect_wasm.wasm"
fi
if [ ! -f "$SRC" ]; then
  echo "error: build artifact not found under $TARGET_DIR/wasm32-unknown-unknown/release/" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
cp -f "$SRC" "$OUT_FILE"

BYTES="$(wc -c < "$OUT_FILE" | tr -d ' ')"
echo "built $OUT_FILE (${BYTES} bytes)"

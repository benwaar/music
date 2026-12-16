#!/bin/bash
# build-opendaw.sh — build the Eno State ZX openDAW device as a PIC WASM side-module
# Usage: ./build-opendaw.sh
#
# Requires: Rust nightly with wasm32-unknown-unknown + rust-src, binaryen (wasm-opt)
# The PIC side-module flags match openDAW's core-wasm/build-wasm.sh exactly.
set -euo pipefail
cd "$(dirname "$0")"

TARGET=wasm32-unknown-unknown
OUT="target/$TARGET/release"
WASM_IN="$OUT/device_eno_state.wasm"
TOOLCHAIN="${DEVICE_TOOLCHAIN:-nightly}"

PIC_RUSTFLAGS="-C relocation-model=pic -C target-feature=+simd128 -C link-arg=--experimental-pic -C link-arg=-shared -C link-arg=--no-check-features -Zunstable-options -Cpanic=immediate-abort -Zdefault-visibility=hidden"

echo "building device-eno-state → PIC wasm32 (side-module)..."
RUSTFLAGS="$PIC_RUSTFLAGS" cargo "+$TOOLCHAIN" build -p device-eno-state --release --target "$TARGET" -Zbuild-std=core

echo ""
echo "checking dylink.0 section..."
if command -v wasm-objdump &>/dev/null; then
  if wasm-objdump -h "$WASM_IN" | grep -q dylink; then
    echo "✓ dylink.0 present"
  else
    echo "✗ dylink.0 MISSING — device-linker will fail"
    exit 1
  fi
else
  echo "(install wabt for section check: brew install wabt)"
fi

if command -v wasm-opt &>/dev/null; then
  WASM_OPT="$OUT/device_eno_state.opt.wasm"
  FEATURES="--enable-bulk-memory --enable-mutable-globals --enable-simd --enable-sign-ext --enable-nontrapping-float-to-int --enable-multivalue --enable-reference-types"
  wasm-opt -Oz $FEATURES "$WASM_IN" -o "$WASM_OPT"
  echo ""
  echo "raw:       $(wc -c < "$WASM_IN" | tr -d ' ') bytes"
  echo "optimised: $(wc -c < "$WASM_OPT" | tr -d ' ') bytes → $WASM_OPT"
else
  echo ""
  echo "output: $(wc -c < "$WASM_IN" | tr -d ' ') bytes → $WASM_IN"
  echo "(install wasm-opt for smaller builds: brew install binaryen)"
fi

echo ""
echo "exports:"
if command -v wasm-objdump &>/dev/null; then
  wasm-objdump -x "$WASM_IN" | grep "Export" -A 20 | grep "func\["
else
  echo "(install wabt for export listing: brew install wabt)"
fi

OPENDAW_DEST="../../../_tools/openDAW/packages/studio/core-wasm/dist/wasm/plugins"
if [ -d "$OPENDAW_DEST" ]; then
  SRC="${WASM_OPT:-$WASM_IN}"
  cp "$SRC" "$OPENDAW_DEST/device_eno_state.wasm"
  echo ""
  echo "copied → $OPENDAW_DEST/device_eno_state.wasm"
fi

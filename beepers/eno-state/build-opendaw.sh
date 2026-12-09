#!/bin/bash
# build-opendaw.sh — build the Eno State ZX openDAW device (WASM)
# Usage: ./build-opendaw.sh
set -euo pipefail
cd "$(dirname "$0")"

echo "building device-eno-state → wasm32..."
cargo build -p device-eno-state --target wasm32-unknown-unknown --release

WASM_IN="target/wasm32-unknown-unknown/release/device_eno_state.wasm"

if command -v wasm-opt &>/dev/null; then
  WASM_OUT="target/wasm32-unknown-unknown/release/device_eno_state.opt.wasm"
  wasm-opt -Oz --enable-nontrapping-float-to-int --enable-bulk-memory "$WASM_IN" -o "$WASM_OUT"
  echo ""
  echo "raw:       $(wc -c < "$WASM_IN" | tr -d ' ') bytes"
  echo "optimised: $(wc -c < "$WASM_OUT" | tr -d ' ') bytes → $WASM_OUT"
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

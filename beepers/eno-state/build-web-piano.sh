#!/bin/bash
# build-web-piano.sh — build the web piano WASM and copy next to index.html
set -euo pipefail
cd "$(dirname "$0")"

echo "building web-piano → wasm32..."
cargo build -p web-piano --target wasm32-unknown-unknown --release

WASM_IN="target/wasm32-unknown-unknown/release/web_piano.wasm"
WASM_OUT="web-piano/web_piano.wasm"

if command -v wasm-opt &>/dev/null; then
  wasm-opt -Oz --enable-nontrapping-float-to-int --enable-bulk-memory "$WASM_IN" -o "$WASM_OUT"
  echo ""
  echo "raw:       $(wc -c < "$WASM_IN" | tr -d ' ') bytes"
  echo "optimised: $(wc -c < "$WASM_OUT" | tr -d ' ') bytes → $WASM_OUT"
else
  cp "$WASM_IN" "$WASM_OUT"
  echo ""
  echo "output: $(wc -c < "$WASM_OUT" | tr -d ' ') bytes → $WASM_OUT"
  echo "(install wasm-opt for smaller builds: brew install binaryen)"
fi

echo ""
echo "serve:  cd web-piano && python3 -m http.server 8080"
echo "open:   http://localhost:8080"

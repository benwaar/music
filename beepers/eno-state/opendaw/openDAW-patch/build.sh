#!/bin/bash
# build.sh — rebuild everything Eno State ZX needs inside openDAW.
# Run after apply.sh, or after changing box schema / registry.rs / the device Rust.
# Usage: ./build.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DAW="${OPENDAW_DIR:-$HERE/../../../../../_tools/openDAW}"
source ~/.nvm/nvm.sh
nvm use 23 >/dev/null

cd "$DAW"
echo "1/3 forge boxes + adapters"
npx turbo run build --filter=@opendaw/studio-forge-boxes --filter=@opendaw/studio-adapters --force
echo "2/3 engine + stock devices (must precede step 3: it does not overwrite ours)"
(cd packages/studio/core-wasm && sh ./build-wasm.sh)
echo "3/3 Eno State ZX device (PIC wasm, copies into core-wasm/dist)"
"$HERE/../../build-opendaw.sh"
rm -rf node_modules/.vite .turbo
echo "done. restart the dev server: ./start.sh"

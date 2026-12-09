#!/bin/bash
# build-plugin.sh — build the Eno State ZX VST3/CLAP plugin
# Usage: ./build-plugin.sh [--install]
set -euo pipefail
cd "$(dirname "$0")"

echo "building eno-state-zx-plugin (VST3 + CLAP)..."
cargo xtask bundle eno-state-zx-plugin --release

VST3="target/bundled/eno-state-zx-plugin.vst3"
CLAP="target/bundled/eno-state-zx-plugin.clap"

echo ""
ls -lh "$VST3/Contents/MacOS/eno-state-zx-plugin"
ls -lh "$CLAP"

if [[ "${1:-}" == "--install" ]]; then
  echo ""
  echo "installing..."
  rm -rf ~/Library/Audio/Plug-Ins/VST3/eno-state-zx.vst3
  cp -r "$VST3" ~/Library/Audio/Plug-Ins/VST3/eno-state-zx.vst3
  mkdir -p ~/Library/Audio/Plug-Ins/CLAP
  cp -r "$CLAP" ~/Library/Audio/Plug-Ins/CLAP/
  echo "installed to ~/Library/Audio/Plug-Ins/{VST3,CLAP}/"
fi

echo ""
echo "run ./test-plugin.sh to validate + render test audio"

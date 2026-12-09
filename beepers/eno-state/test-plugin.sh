#!/bin/bash
# test-plugin.sh — validate and test the Eno State ZX VST3 plugin
# Run after build-plugin.sh. Two stages:
#   1. pluginval — structural validation (all sample rates, block sizes, automation)
#   2. test_plugin.py — load plugin, send MIDI scale, render WAV, check output
# Usage: ./test-plugin.sh
set -euo pipefail
cd "$(dirname "$0")"

VST3="target/bundled/eno-state-zx-plugin.vst3"

if [ ! -d "$VST3" ]; then
  echo "error: $VST3 not found — run ./build-plugin.sh first"
  exit 1
fi

PASS=0
FAIL=0

# 1. pluginval — structural validation
PLUGINVAL="/Applications/pluginval.app/Contents/MacOS/pluginval"
if [ -x "$PLUGINVAL" ]; then
  echo "=== pluginval (strictness 5) ==="
  if "$PLUGINVAL" --validate "$VST3" --strictness-level 5; then
    PASS=$((PASS + 1))
  else
    echo "FAIL: pluginval"
    FAIL=$((FAIL + 1))
  fi
else
  echo "skip: pluginval not installed (brew install --cask pluginval)"
fi

# 2. test_plugin.py — MIDI render test
echo ""
echo "=== MIDI render test ==="
TOOLS_DIR="$(dirname "$0")/../tools"
if [ -f "$TOOLS_DIR/test_plugin.py" ]; then
  if command -v python3 &>/dev/null && python3 -c "import pedalboard" 2>/dev/null; then
    if python3 -I "$TOOLS_DIR/test_plugin.py" "$VST3"; then
      PASS=$((PASS + 1))
    else
      echo "FAIL: MIDI render test"
      FAIL=$((FAIL + 1))
    fi
  else
    echo "skip: pedalboard not installed (pip install pedalboard numpy)"
  fi
else
  echo "skip: tools/test_plugin.py not found"
fi

# 3. cargo tests — plugin integration tests
echo ""
echo "=== cargo test (plugin) ==="
if cargo test -p eno-state-zx-plugin --quiet 2>&1; then
  PASS=$((PASS + 1))
else
  echo "FAIL: cargo test"
  FAIL=$((FAIL + 1))
fi

echo ""
if [ "$FAIL" -gt 0 ]; then
  echo "RESULT: $PASS passed, $FAIL failed"
  exit 1
else
  echo "RESULT: $PASS passed — all good"
fi

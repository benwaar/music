#!/usr/bin/env bash
set -euo pipefail
#
# Build local tool binaries into _tools/bin/.
#
# Clones, builds, and installs chip-rendering tools that aren't available
# as brew bottles. Idempotent — skips tools that are already built.
#
# Tools built:
#   sidplayfp   — SID → wav (from libsidplayfp/sidplayfp)
#
# Prerequisites:
#   brew install libsidplayfp autoconf automake libtool pkg-config
#
# Usage:
#   bash scripts/build_tools.sh

cd "$(dirname "$0")/.."
ROOT="$(pwd)"

TOOLS_DIR="$ROOT/_tools"
BIN_DIR="$TOOLS_DIR/bin"
SRC_DIR="$TOOLS_DIR/src"

mkdir -p "$BIN_DIR" "$SRC_DIR"

# ---------------------------------------------------------------------------
# sidplayfp — CLI player/renderer using libsidplayfp
# ---------------------------------------------------------------------------
if [ -f "$BIN_DIR/sidplayfp" ]; then
  echo "sidplayfp already built"
else
  echo "Building sidplayfp..."
  SIDPLAY_SRC="$SRC_DIR/sidplayfp"

  if [ ! -d "$SIDPLAY_SRC" ]; then
    git clone --depth 1 https://github.com/libsidplayfp/sidplayfp.git "$SIDPLAY_SRC"
  fi

  cd "$SIDPLAY_SRC"
  export PATH="/opt/homebrew/opt/libtool/libexec/gnubin:$PATH"
  autoreconf -ivf 2>/dev/null || {
    echo "autoreconf not found — installing autotools..."
    brew install autoconf automake libtool
    export PATH="/opt/homebrew/opt/libtool/libexec/gnubin:$PATH"
    autoreconf -ivf
  }

  PKG_CONFIG_PATH="$(brew --prefix libsidplayfp)/lib/pkgconfig:${PKG_CONFIG_PATH:-}" \
    ./configure --prefix="$TOOLS_DIR/local"

  make -j"$(sysctl -n hw.ncpu)"
  cp src/sidplayfp "$BIN_DIR/"
  echo "Installed: $BIN_DIR/sidplayfp"
  cd "$ROOT"
fi

# ---------------------------------------------------------------------------
# openmpt123 — MOD/XM → wav (check brew, don't rebuild)
# ---------------------------------------------------------------------------
if command -v openmpt123 &>/dev/null; then
  echo "openmpt123 available (brew)"
elif [ -f "$BIN_DIR/openmpt123" ]; then
  echo "openmpt123 already built"
else
  echo "openmpt123 not found — install with: brew install libopenmpt"
  exit 1
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo ""
echo "=== _tools/bin/ ==="
ls -1 "$BIN_DIR"
echo ""
echo "openmpt123: $(which openmpt123 2>/dev/null || echo "$BIN_DIR/openmpt123")"

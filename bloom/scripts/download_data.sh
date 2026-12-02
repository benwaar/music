#!/usr/bin/env bash
# Download SID (HVSC) and MOD (Mod Archive) chip music archives.
#
# Usage:
#   ./scripts/download_data.sh
#   ./scripts/download_data.sh --full          # full HVSC collection (~84 MB)
#   ./scripts/download_data.sh --types sid     # only SID
#   ./scripts/download_data.sh --types mod     # only MOD
#   ./scripts/download_data.sh --out _data     # output directory
#
# Requirements:
#   p7zip   — brew install p7zip   (SID extraction)
#   python3 — standard library only
set -euo pipefail

# ── defaults ──────────────────────────────────────────────────────────────────
OUT_DIR="${OUT_DIR:-_data}"
FULL=""
TYPES="sid mod"

# ── arg parsing ───────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case "$1" in
    --full)       FULL="--full"; shift ;;
    --types)      TYPES="$2"; shift 2 ;;
    --out)        OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,12p' "$0" | sed 's/^# //'
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="$REPO_ROOT/$OUT_DIR"

echo "Output root: $OUT_DIR"
mkdir -p "$OUT_DIR"

# ── SID ───────────────────────────────────────────────────────────────────────
if echo "$TYPES" | grep -qw "sid"; then
  echo ""
  echo "=== SID (HVSC) ==="
  if ! command -v 7za &>/dev/null; then
    echo "ERROR: p7zip not found. Install with: brew install p7zip" >&2
    exit 1
  fi
  python3 "$SCRIPT_DIR/download_hvsc.py" $FULL --out "$OUT_DIR/hvsc"
fi

# ── MOD ───────────────────────────────────────────────────────────────────────
if echo "$TYPES" | grep -qw "mod"; then
  echo ""
  echo "=== MOD (Mod Archive) ==="
  python3 "$SCRIPT_DIR/download_modarchive.py" --out "$OUT_DIR/modarchive"
fi

echo ""
echo "Done. Data in: $OUT_DIR"

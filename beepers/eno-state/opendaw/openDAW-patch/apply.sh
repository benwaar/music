#!/bin/bash
# apply.sh — recreate the Eno State ZX changes inside a fresh openDAW checkout.
# Usage: ./apply.sh [path-to-openDAW]   (default: <repo>/_tools/openDAW)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TARGET="${1:-$HERE/../../../../../_tools/openDAW}"
cp -R "$HERE/overlay/." "$TARGET/"
cd "$TARGET"
if git apply --check "$HERE/modified.patch" 2>/dev/null; then
  git apply "$HERE/modified.patch"
else
  echo "modified.patch does not apply cleanly (already applied, or upstream moved). Check manually."
fi
echo "Next: nvm use 23 && npx turbo run build --filter=@opendaw/studio-forge-boxes --filter=@opendaw/studio-adapters --force"

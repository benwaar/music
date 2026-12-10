#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="$REPO_ROOT/docs/presentations"

mkdir -p "$OUT_DIR"

for project in beepers bloom chant drift prism signal-hunt; do
  src="$REPO_ROOT/$project/docs/presentation.md"
  if [ -f "$src" ]; then
    echo "$project → $OUT_DIR/$project.pdf"
    npx --yes @marp-team/marp-cli --pdf --allow-local-files "$src" -o "$OUT_DIR/$project.pdf"
  else
    echo "SKIP $project (no presentation.md)"
  fi
done

echo "Done. $(ls "$OUT_DIR"/*.pdf | wc -l | tr -d ' ') PDFs in $OUT_DIR"

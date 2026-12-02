#!/usr/bin/env bash
# Activate venv and run a command inside it.
# Usage: ./run.sh pytest tests/
#        ./run.sh mypy bloom/
#        ./run.sh python scripts/something.py

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/.venv/bin/activate"
exec "$@"

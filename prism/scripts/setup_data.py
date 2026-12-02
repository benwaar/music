"""Set up the training data — download and import in one step.

Usage:
    ./run.sh python scripts/setup_data.py

Runs download_lakh.py then import_lakh.py. Skips steps already done.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_IMPORTED = _ROOT / "_data" / "melodies" / "imported"


def _run(script: str, *args: str) -> None:
    cmd = [sys.executable, str(_ROOT / "scripts" / script), *args]
    print(f"\n{'='*60}")
    print(f"  Running: {script}")
    print(f"{'='*60}\n")
    result = subprocess.run(cmd, cwd=str(_ROOT))
    if result.returncode != 0:
        raise SystemExit(f"{script} failed with exit code {result.returncode}")


def main() -> None:
    _run("download_lakh.py")
    _run("import_lakh.py")

    count = len(list(_IMPORTED.glob("*.json"))) if _IMPORTED.exists() else 0
    print(f"\n[done] {count} melodies ready in {_IMPORTED}")


if __name__ == "__main__":
    main()

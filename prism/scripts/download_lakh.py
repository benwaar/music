"""Download a sample of real MIDI files from the Lakh Clean MIDI Dataset.

Usage:
    ./run.sh python scripts/download_lakh.py

Downloads ~300 MIDI files from the Lakh Clean MIDI mirror on GitHub
(ryohey/lakh-midi), saves them to _data/lakh_sample/.

Re-runs skip if already populated.
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.parse
import urllib.request
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_SAMPLE_DIR = _ROOT / "_data" / "lakh_sample"
_TARGET = 300
_SEED = 42
_REPO = "ryohey/lakh-midi"
_BRANCH = "main"
_SUBDIR = "clean_midi"


def _list_midi_files() -> list[str]:
    """Fetch the full file tree from GitHub and return MIDI paths."""
    url = f"https://api.github.com/repos/{_REPO}/git/trees/{_BRANCH}:{_SUBDIR}?recursive=1"
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    return [t["path"] for t in data["tree"] if t["type"] == "blob" and t["path"].endswith(".mid")]


def download_sample(target: int, skip_existing: bool) -> None:
    existing = list(_SAMPLE_DIR.glob("*.mid")) if _SAMPLE_DIR.exists() else []
    if skip_existing and len(existing) >= target:
        print(f"[skip] {_SAMPLE_DIR} already has {len(existing)} files")
        return

    _SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[list] Fetching file list from {_REPO}...")
    all_files = _list_midi_files()
    print(f"[list] {len(all_files)} MIDI files in repo")

    rng = random.Random(_SEED)
    sample = rng.sample(all_files, min(target, len(all_files)))

    downloaded = 0
    failed = 0
    for i, path in enumerate(sample, 1):
        fname = path.replace("/", "_")
        dest = _SAMPLE_DIR / fname
        if dest.exists():
            downloaded += 1
            continue
        raw_url = (
            f"https://raw.githubusercontent.com/{_REPO}/{_BRANCH}"
            f"/{_SUBDIR}/{urllib.parse.quote(path)}"
        )
        try:
            urllib.request.urlretrieve(raw_url, str(dest))
            downloaded += 1
        except Exception as e:
            failed += 1
            if failed <= 5:
                print(f"  FAILED {path}: {e}")

        if i % 50 == 0:
            print(f"  [{i}/{len(sample)}] {downloaded} ok, {failed} failed")

    print(f"\n[done] {downloaded} downloaded, {failed} failed -> {_SAMPLE_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Lakh MIDI sample")
    parser.add_argument("--no-skip", action="store_true")
    parser.add_argument("--count", type=int, default=_TARGET)
    args = parser.parse_args()
    download_sample(args.count, not args.no_skip)


if __name__ == "__main__":
    main()

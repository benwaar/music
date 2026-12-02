"""Download and sample the XMIDI dataset.

Usage:
    ./run.sh python scripts/download_xmidi.py

Downloads XMIDI zip from Google Drive, extracts it, then samples ~300 files
balanced across emotion/genre categories into _data/xmidi_sample/.

Re-runs are fast: each step is skipped when the output already exists.
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import gdown  # type: ignore[import-untyped]

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent
_RAW_DIR = _ROOT / "_data" / "xmidi_raw"
_ZIP_PATH = _RAW_DIR / "xmidi.zip"
_SAMPLE_DIR = _ROOT / "_data" / "xmidi_sample"

# Google Drive file ID from the XMIDI README
_GDRIVE_FILE_ID = "1qDkSH31x7jN8X-2RyzB9wuxGji4QxYyA"
_GDRIVE_URL = f"https://drive.google.com/uc?id={_GDRIVE_FILE_ID}"

_TARGET_TOTAL = 300
_MIDI_GLOB_PATTERNS = ("*.midi", "*.mid")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_midi_files(directory: Path) -> list[Path]:
    """Return all MIDI files under directory, sorted."""
    files: list[Path] = []
    for pattern in _MIDI_GLOB_PATTERNS:
        files.extend(directory.rglob(pattern))
    return sorted(files)


def _parse_xmidi_name(path: Path) -> tuple[str, str] | None:
    """Extract (emotion, genre) from XMIDI_<Emotion>_<Genre>_<ID>.midi.

    Returns None if the name does not match the pattern.
    """
    stem = path.stem  # e.g. XMIDI_Happy_Pop_001
    parts = stem.split("_")
    # Minimum: XMIDI + Emotion + Genre + ID  → 4 parts
    if len(parts) < 4 or parts[0].upper() != "XMIDI":
        return None
    return parts[1], parts[2]


def _sample_balanced(files: list[Path], target: int) -> list[Path]:
    """Return up to target files balanced across (emotion, genre) pairs.

    Uses round-robin over sorted category buckets so the sample is
    reproducible and spread evenly.
    """
    buckets: dict[tuple[str, str], list[Path]] = defaultdict(list)
    unmatched: list[Path] = []

    for f in files:
        parsed = _parse_xmidi_name(f)
        if parsed:
            buckets[parsed].append(f)
        else:
            unmatched.append(f)

    if not buckets:
        # Fallback: no parseable filenames — just take first target files
        return files[:target]

    sorted_keys = sorted(buckets)
    sample: list[Path] = []
    max_rounds = max(len(v) for v in buckets.values())

    for round_idx in range(max_rounds):
        if len(sample) >= target:
            break
        for key in sorted_keys:
            if len(sample) >= target:
                break
            bucket = buckets[key]
            if round_idx < len(bucket):
                sample.append(bucket[round_idx])

    return sample


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def step_download(skip_existing: bool) -> None:
    """Download xmidi.zip from Google Drive."""
    if skip_existing and _ZIP_PATH.exists():
        print(f"[skip] {_ZIP_PATH} already exists")
        return

    _RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[download] Fetching XMIDI zip from Google Drive → {_ZIP_PATH}")
    gdown.download(_GDRIVE_URL, str(_ZIP_PATH), quiet=False)
    print(f"[download] Done — {_ZIP_PATH.stat().st_size / 1_048_576:.1f} MB")


def step_extract(skip_existing: bool) -> None:
    """Extract xmidi.zip into _data/xmidi_raw/."""
    extract_marker = _RAW_DIR / ".extracted"
    if skip_existing and extract_marker.exists():
        print(f"[skip] Already extracted ({_RAW_DIR})")
        return

    if not _ZIP_PATH.exists():
        raise FileNotFoundError(f"Zip not found: {_ZIP_PATH} — run download step first")

    print(f"[extract] Extracting {_ZIP_PATH} → {_RAW_DIR}")
    with zipfile.ZipFile(_ZIP_PATH, "r") as zf:
        zf.extractall(_RAW_DIR)
    extract_marker.touch()

    midi_count = len(_find_midi_files(_RAW_DIR))
    print(f"[extract] Done — {midi_count} MIDI files found under {_RAW_DIR}")


def step_sample(skip_existing: bool) -> None:
    """Sample ~300 balanced files into _data/xmidi_sample/."""
    if skip_existing and _SAMPLE_DIR.exists() and any(_SAMPLE_DIR.iterdir()):
        existing = len(_find_midi_files(_SAMPLE_DIR))
        print(f"[skip] Sample dir already populated ({existing} files)")
        return

    all_files = _find_midi_files(_RAW_DIR)
    # Exclude the zip itself and any non-MIDI noise
    midi_files = [f for f in all_files if _parse_xmidi_name(f) is not None]
    print(f"[sample] {len(midi_files)} parseable XMIDI files available")

    sample = _sample_balanced(midi_files, _TARGET_TOTAL)
    print(f"[sample] Sampled {len(sample)} files")

    _SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for src in sample:
        shutil.copy2(src, _SAMPLE_DIR / src.name)

    # Print per-emotion and per-genre summary
    emotion_counts: dict[str, int] = defaultdict(int)
    genre_counts: dict[str, int] = defaultdict(int)
    for f in sample:
        parsed = _parse_xmidi_name(f)
        if parsed:
            emotion, genre = parsed
            emotion_counts[emotion] += 1
            genre_counts[genre] += 1

    print("\n--- Sample summary ---")
    print(f"Total files: {len(sample)}")
    print("\nPer emotion:")
    for emotion, count in sorted(emotion_counts.items()):
        print(f"  {emotion:<20} {count}")
    print("\nPer genre:")
    for genre, count in sorted(genre_counts.items()):
        print(f"  {genre:<20} {count}")
    print(f"\nSample written to: {_SAMPLE_DIR}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Download and sample the XMIDI dataset")
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="Re-download and re-sample even if outputs already exist",
    )
    args = parser.parse_args()
    skip_existing = not args.no_skip

    step_download(skip_existing)
    step_extract(skip_existing)
    step_sample(skip_existing)
    print("\n[done] XMIDI sample ready.")


if __name__ == "__main__":
    main()

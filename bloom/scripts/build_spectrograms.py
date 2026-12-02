#!/usr/bin/env python3
"""
Render chip files to WAV, slice into segments, compute mel-spectrograms, and save as .npy.

Pipeline:
  1. Render: SID → WAV via sidplayfp, MOD → WAV via openmpt123
  2. Slice:  WAV → fixed-length non-overlapping segments (default 4s)
  3. Spectrogram: segment → log-mel spectrogram (N_MELS=128, normalised to [-1, 1])
  4. Save:  _data/spectrograms/{sid,mod}/<stem>_<n>.npy

Usage:
    python scripts/build_spectrograms.py
    python scripts/build_spectrograms.py --types sid mod
    python scripts/build_spectrograms.py --duration 8
    python scripts/build_spectrograms.py --data _data --out _data/spectrograms
    python scripts/build_spectrograms.py --skip-render --skip-slice

Requirements:
    sidplayfp   — brew install sidplayfp
    openmpt123  — brew install openmpt123
    librosa, numpy, soundfile  — pip install librosa numpy soundfile
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

# ── constants (must match bloom/data/spectrograms.py) ─────────────────────────
SAMPLE_RATE: int = 22050
N_FFT: int = 2048
HOP_LENGTH: int = 512
N_MELS: int = 128
CHIP_TYPES: list[str] = ["sid", "mod"]

# ── helpers ───────────────────────────────────────────────────────────────────

def source_files(chip_type: str, data_dir: Path) -> list[Path]:
    """Return raw chip source files for one chip type."""
    if chip_type == "sid":
        return sorted((data_dir / "hvsc" / "sid").glob("*.sid"))
    if chip_type == "mod":
        return sorted(
            list((data_dir / "modarchive" / "mod").glob("*.mod"))
            + list((data_dir / "modarchive" / "xm").glob("*.xm"))
        )
    raise ValueError(f"Unknown chip type: {chip_type}")


TOOLS_BIN = Path(__file__).resolve().parent.parent / "_tools" / "bin"


def _find_tool(name: str) -> str:
    """Return path to a tool, checking _tools/bin/ first."""
    local = TOOLS_BIN / name
    if local.exists():
        return str(local)
    return name


def render_to_wav(src: Path, wav_dir: Path, chip_type: str) -> Path | None:
    """Render one chip file to WAV. Returns path on success, None on failure."""
    wav_path = wav_dir / f"{src.stem}.wav"
    if wav_path.exists():
        return wav_path

    wav_dir.mkdir(parents=True, exist_ok=True)
    if chip_type == "sid":
        cmd = [_find_tool("sidplayfp"), "--sidlite", f"-w{wav_path}", "-t60", str(src)]
        result = subprocess.run(cmd, capture_output=True, timeout=120)
        if result.returncode != 0:
            print(f"  WARN: render failed for {src.name}", file=sys.stderr)
            return None
    elif chip_type == "mod":
        shell_cmd = (
            f'"{_find_tool("openmpt123")}" --batch --stdout --samplerate {SAMPLE_RATE}'
            f' --channels 1 --no-float "{src.resolve()}" 2>/dev/null'
            f' | ffmpeg -f s16le -ar {SAMPLE_RATE} -ac 1 -i - "{wav_path}" -y -loglevel error'
        )
        result = subprocess.run(shell_cmd, shell=True, capture_output=True, timeout=120)
        if result.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size < 1000:
            print(f"  WARN: render failed for {src.name}", file=sys.stderr)
            wav_path.unlink(missing_ok=True)
            return None
    else:
        return None
    return wav_path


def slice_wav(wav_path: Path, seg_dir: Path, duration: int) -> list[Path]:
    """Slice WAV into fixed-length segments. Returns list of written paths."""
    n_samples = duration * SAMPLE_RATE
    stem = wav_path.stem

    existing = list(seg_dir.glob(f"{stem}_*.wav"))
    if existing:
        return existing

    seg_dir.mkdir(parents=True, exist_ok=True)
    audio, _ = librosa.load(str(wav_path), sr=SAMPLE_RATE, mono=True)

    segments: list[Path] = []
    for i, start in enumerate(range(0, len(audio) - n_samples + 1, n_samples)):
        chunk = audio[start : start + n_samples]
        rms = float(np.sqrt(np.mean(chunk**2)))
        if rms < 0.005:
            continue  # skip silent chunks
        out_path = seg_dir / f"{stem}_{i:04d}.wav"
        sf.write(str(out_path), chunk, SAMPLE_RATE)
        segments.append(out_path)
    return segments


def wav_to_spectrogram(wav_path: Path) -> "np.ndarray[tuple[int, int], np.dtype[np.float32]]":
    """Load WAV and return normalised log-mel spectrogram as float32 array."""
    audio: np.ndarray = librosa.load(str(wav_path), sr=SAMPLE_RATE, mono=True)[0]
    mel: np.ndarray = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    log_mel: np.ndarray = librosa.power_to_db(mel, ref=np.max)
    # Normalise to [-1, 1]
    min_val = float(log_mel.min())
    max_val = float(log_mel.max())
    normalised: np.ndarray
    if max_val > min_val:
        normalised = 2.0 * (log_mel - min_val) / (max_val - min_val) - 1.0
    else:
        normalised = np.zeros_like(log_mel)
    result: np.ndarray = normalised.astype(np.float32)
    return result


def save_spectrogram(spec: np.ndarray, out_dir: Path, stem: str, idx: int) -> Path:
    """Save spectrogram array as .npy file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem}_{idx:04d}.npy"
    np.save(str(out_path), spec)
    return out_path


# ── pipeline ──────────────────────────────────────────────────────────────────

def build_chip_type(
    chip_type: str,
    data_dir: Path,
    out_dir: Path,
    skip_render: bool,
    skip_slice: bool,
    duration: int,
    limit: int | None,
) -> int:
    """Run the full pipeline for one chip type. Returns count of spectrograms saved."""
    wav_dir = data_dir / "rendered_wav" / chip_type
    seg_dir = data_dir / "segments" / chip_type
    spec_dir = out_dir / chip_type
    spec_dir.mkdir(parents=True, exist_ok=True)

    sources = source_files(chip_type, data_dir)
    if limit is not None:
        sources = sources[:limit]

    if not sources and not skip_render:
        print(f"  No source files found for {chip_type} in {data_dir}")
        return 0

    # Step 1: render
    if skip_render:
        wavs = sorted(wav_dir.glob("*.wav")) if wav_dir.exists() else []
    else:
        wavs = []
        for src in sources:
            wav = render_to_wav(src, wav_dir, chip_type)
            if wav:
                wavs.append(wav)
        print(f"  Rendered {len(wavs)}/{len(sources)} files")

    # Step 2: slice
    if skip_slice:
        segs = sorted(seg_dir.glob("*.wav")) if seg_dir.exists() else []
    else:
        segs = []
        for wav in wavs:
            segs.extend(slice_wav(wav, seg_dir, duration))
        print(f"  Sliced into {len(segs)} segments")

    # Step 3: spectrogram
    saved = 0
    for i, seg in enumerate(segs):
        out_path = spec_dir / f"{seg.stem}.npy"
        if out_path.exists():
            saved += 1
            continue
        spec = wav_to_spectrogram(seg)
        np.save(str(out_path), spec)
        saved += 1

    print(f"  Spectrograms saved: {saved}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build chip-music mel-spectrogram dataset."
    )
    parser.add_argument(
        "--types",
        nargs="+",
        default=CHIP_TYPES,
        choices=CHIP_TYPES,
        help="Chip types to process (default: all)",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("_data"),
        help="Root data directory (default: _data)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("_data/spectrograms"),
        help="Output directory for spectrograms (default: _data/spectrograms)",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=4,
        help="Segment duration in seconds (default: 4)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit source files per chip type (useful for testing)",
    )
    parser.add_argument(
        "--skip-render",
        action="store_true",
        help="Skip render step — use existing WAVs",
    )
    parser.add_argument(
        "--skip-slice",
        action="store_true",
        help="Skip slice step — use existing segment WAVs",
    )
    args = parser.parse_args()

    for chip_type in args.types:
        print(f"\n=== {chip_type.upper()} ===")
        count = build_chip_type(
            chip_type=chip_type,
            data_dir=args.data,
            out_dir=args.out,
            skip_render=args.skip_render,
            skip_slice=args.skip_slice,
            duration=args.duration,
            limit=args.limit,
        )
        print(f"  Total: {count} spectrograms")

    print("\nDone.")


if __name__ == "__main__":
    main()

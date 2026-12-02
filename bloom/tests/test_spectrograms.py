"""Tests for SpectrogramDataset.

Uses a small fixture in a tmp_path: two chip types (sid, mod) with one
wav file each, plus a hand-crafted metadata.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bloom.data.spectrograms import (
    CHIP_TYPES,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SR,
    SpectrogramDataset,
)

GLOBAL_MIN = -80.0
GLOBAL_MAX = 0.0


def _write_sine_wav(path: Path, freq: float = 440.0, duration: float = 1.0) -> None:
    """Write a short sine-wave wav file."""
    t = np.linspace(0, duration, int(SR * duration), endpoint=False)
    audio = (np.sin(2 * np.pi * freq * t) * 0.9).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, SR)


def _make_fixture(tmp_path: Path) -> Path:
    """Create a minimal dataset fixture with two chip types."""
    segments_dir = tmp_path / "segments"
    chip_types = ["sid", "mod"]

    wav_paths: list[str] = []
    for chip in chip_types:
        wav = segments_dir / chip / "clip_001.wav"
        _write_sine_wav(wav)
        wav_paths.append(f"{chip}/clip_001.wav")

    metadata = {
        "normalisation": {"min": GLOBAL_MIN, "max": GLOBAL_MAX},
        "chip_types": chip_types,
        "splits": {
            "train": wav_paths,
            "val": [],
            "test": [],
        },
    }
    (segments_dir / "metadata.json").write_text(json.dumps(metadata))
    return segments_dir


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_dataset_length(tmp_path: Path) -> None:
    segments_dir = _make_fixture(tmp_path)
    ds = SpectrogramDataset(segments_dir, split="train")
    assert len(ds) == 2


def test_dataset_item_shape(tmp_path: Path) -> None:
    segments_dir = _make_fixture(tmp_path)
    ds = SpectrogramDataset(segments_dir, split="train")
    spec, chip_idx = ds[0]
    # Shape: (1, N_MELS, T)
    assert spec.ndim == 3
    assert spec.shape[0] == 1
    assert spec.shape[1] == N_MELS


def test_dataset_item_normalised_range(tmp_path: Path) -> None:
    segments_dir = _make_fixture(tmp_path)
    ds = SpectrogramDataset(segments_dir, split="train")
    spec, _ = ds[0]
    # Normalised values should be within [-1, 1] (with floating-point slack).
    assert float(spec.min()) >= -1.1
    assert float(spec.max()) <= 1.1


def test_dataset_chip_index(tmp_path: Path) -> None:
    segments_dir = _make_fixture(tmp_path)
    ds = SpectrogramDataset(segments_dir, split="train")
    chip_types = ["sid", "mod"]
    for i in range(len(ds)):
        _, chip_idx = ds[i]
        assert chip_idx in range(len(chip_types))


def test_dataset_chip_filter(tmp_path: Path) -> None:
    segments_dir = _make_fixture(tmp_path)
    ds = SpectrogramDataset(segments_dir, split="train", chip_filter=["sid"])
    assert len(ds) == 1
    _, chip_idx = ds[0]
    assert chip_idx == 0  # "sid" is first


def test_dataset_chip_filter_unknown_raises(tmp_path: Path) -> None:
    segments_dir = _make_fixture(tmp_path)
    with pytest.raises(ValueError, match="Unknown chip types"):
        SpectrogramDataset(segments_dir, split="train", chip_filter=["unknown"])


def test_dataset_split_none_loads_all(tmp_path: Path) -> None:
    """split=None should load files from all splits."""
    segments_dir = _make_fixture(tmp_path)
    ds_all = SpectrogramDataset(segments_dir, split=None)
    ds_train = SpectrogramDataset(segments_dir, split="train")
    # fixture only has train files, so both should have same length
    assert len(ds_all) == len(ds_train)


def test_constants_match_drift() -> None:
    """Ensure constants match drift's dataset exactly."""
    assert SR == 22050
    assert N_FFT == 2048
    assert HOP_LENGTH == 512
    assert N_MELS == 128

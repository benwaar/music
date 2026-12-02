"""Paired spectrogram dataset for pix2pix training.

Paired data means: same musical content rendered through two different chip
emulators. For example, the same SID tracker track exported as both SID audio
and MOD audio — where every file in the source set has a corresponding file
in the target set with matching stems.

HOW TO CREATE PAIRED DATA
--------------------------
Drift's data is organised by chip type, not by track, so no paired data exists
out of the box. To create it:

1. Find tracks that exist in both chip formats. The drift metadata has each
   segment named {track_stem}_{segment_idx:03d}.wav. Run:

       python scripts/find_paired_stems.py \\
           --data-dir _data/segments \\
           --source sid --target mod \\
           --out data/paired_spectrograms/metadata_paired.json

   This script should:
   - Glob all stems in sid/ and mod/ subdirectories.
   - Find stems that appear in both.
   - Write metadata_paired.json with the matched pair list.

2. If no overlap exists (chip types were sourced from different tracks):
   - Render the same MIDI/module file through both emulators.
   - Segment both outputs at identical timestamps (same hop/window params).
   - Save as sid/{stem}_{idx:03d}.wav and mod/{stem}_{idx:03d}.wav.

3. Build metadata:
       from bloom.data.paired import build_paired_metadata
       build_paired_metadata(Path("data/paired_spectrograms"), "sid", "mod")

The resulting metadata_paired.json has the format expected by
PairedSpectrogramDataset.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Literal

import librosa
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from bloom.data.spectrograms import HOP_LENGTH, N_FFT, N_MELS, SR


class PairedSpectrogramDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Dataset returning (source, target) spectrogram pairs.

    Both spectrograms are for the same musical content rendered through
    different chip emulators. Pairs are encoded in a JSON metadata file.

    Args:
        data_dir: Root directory containing chip-type subdirectories and
                  metadata_paired.json.
        split: Dataset split — "train", "val", "test", or None for all data.
        metadata_path: Explicit path to paired metadata JSON.
                       Defaults to data_dir / "metadata_paired.json".
    """

    def __init__(
        self,
        data_dir: Path,
        split: Literal["train", "val", "test"] | None = "train",
        metadata_path: Path | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)

        meta_path = metadata_path or self.data_dir / "metadata_paired.json"
        with open(meta_path) as fh:
            meta: dict[str, Any] = json.load(fh)

        self.global_min: float = meta["normalisation"]["min"]
        self.global_max: float = meta["normalisation"]["max"]

        if split is None:
            all_pairs: list[dict[str, str]] = []
            for split_pairs in meta["splits"].values():
                all_pairs.extend(split_pairs)
        else:
            all_pairs = meta["splits"][split]

        self.pairs: list[tuple[Path, Path]] = [
            (self.data_dir / p["source"], self.data_dir / p["target"])
            for p in all_pairs
        ]

    def __len__(self) -> int:
        return len(self.pairs)

    def _load_spec(self, path: Path) -> torch.Tensor:
        """Load a wav file and return a normalised mel-spectrogram.

        Returns:
            Tensor of shape (1, N_MELS, N_MELS). Values in [-1, 1].
        """
        y, _ = librosa.load(str(path), sr=SR, mono=True)
        S = librosa.feature.melspectrogram(
            y=y, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
        )
        S_db = librosa.power_to_db(S, ref=np.max)
        S_norm = (
            2.0 * (S_db - self.global_min) / (self.global_max - self.global_min) - 1.0
        )
        # Crop or pad time axis to N_MELS so the spectrogram is square.
        t = S_norm.shape[1]
        target = N_MELS
        if t >= target:
            start = (t - target) // 2
            S_norm = S_norm[:, start : start + target]
        else:
            pad_total = target - t
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            S_norm = np.pad(S_norm, ((0, 0), (pad_left, pad_right)), constant_values=-1.0)

        return torch.FloatTensor(S_norm).unsqueeze(0)  # (1, N_MELS, N_MELS)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        source_path, target_path = self.pairs[idx]
        return self._load_spec(source_path), self._load_spec(target_path)


def build_paired_metadata(
    data_dir: Path,
    source_chip: str,
    target_chip: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> dict[str, Any]:
    """Find matching stems across two chip directories and write metadata_paired.json.

    Matches files by stem (filename without extension). Only stems present in
    both chip directories are included.

    Args:
        data_dir: Root directory containing source_chip/ and target_chip/ subdirs.
        source_chip: Name of the source chip subdirectory (e.g. "sid").
        target_chip: Name of the target chip subdirectory (e.g. "mod").
        train_ratio: Fraction of pairs for training.
        val_ratio: Fraction of pairs for validation. Remainder goes to test.

    Returns:
        Metadata dict (also written to data_dir / "metadata_paired.json").

    Raises:
        ValueError: If no matching stems are found.
    """
    data_dir = Path(data_dir)
    source_dir = data_dir / source_chip
    target_dir = data_dir / target_chip

    source_stems = {f.stem: f for f in source_dir.glob("*.wav")}
    target_stems = {f.stem: f for f in target_dir.glob("*.wav")}
    matched = sorted(set(source_stems) & set(target_stems))

    if not matched:
        raise ValueError(
            f"No matching stems found between {source_dir} and {target_dir}. "
            "See the module docstring for how to create paired data."
        )

    # Compute global normalisation stats from a sample of files.
    sample_files = random.sample(
        [source_stems[s] for s in matched] + [target_stems[s] for s in matched],
        min(500, len(matched) * 2),
    )
    db_min_vals: list[float] = []
    db_max_vals: list[float] = []
    for path in sample_files:
        y, _ = librosa.load(str(path), sr=SR, mono=True)
        S = librosa.feature.melspectrogram(
            y=y, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
        )
        S_db = librosa.power_to_db(S, ref=np.max)
        db_min_vals.append(float(S_db.min()))
        db_max_vals.append(float(S_db.max()))

    global_min = float(np.min(db_min_vals))
    global_max = float(np.max(db_max_vals))

    shuffled = matched[:]
    random.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    def _pair(stem: str) -> dict[str, str]:
        return {
            "source": str(source_stems[stem].relative_to(data_dir)),
            "target": str(target_stems[stem].relative_to(data_dir)),
        }

    splits: dict[str, list[dict[str, str]]] = {
        "train": [_pair(s) for s in shuffled[:n_train]],
        "val": [_pair(s) for s in shuffled[n_train : n_train + n_val]],
        "test": [_pair(s) for s in shuffled[n_train + n_val :]],
    }

    metadata: dict[str, Any] = {
        "normalisation": {"min": global_min, "max": global_max},
        "splits": splits,
        "source_chip": source_chip,
        "target_chip": target_chip,
    }

    out_path = data_dir / "metadata_paired.json"
    with open(out_path, "w") as fh:
        json.dump(metadata, fh, indent=2)

    return metadata


def get_paired_dataloader(
    data_dir: Path,
    split: Literal["train", "val", "test"] | None = "train",
    batch_size: int = 4,
    num_workers: int = 4,
    shuffle: bool | None = None,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Create a DataLoader for paired spectrograms.

    Args:
        data_dir: Root directory containing chip-type subdirs + metadata_paired.json.
        split: Dataset split to load.
        batch_size: Samples per batch. Pix2pix typically uses batch_size=1.
        num_workers: Dataloader worker processes.
        shuffle: Whether to shuffle. Defaults to True for train split.

    Returns:
        Configured DataLoader.
    """
    dataset = PairedSpectrogramDataset(data_dir=data_dir, split=split)
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

"""Chip-tune Mel-spectrogram dataset for GAN training.

Adapted from drift's ChiptuneSpectrogramDataset. Loads pre-sliced
segment wav files organised by chip type, converts them to normalised
Mel-spectrograms, and returns (spectrogram_tensor, chip_type_index) pairs.

Constants match drift exactly so spectrograms are compatible:
    SR=22050, N_FFT=2048, HOP_LENGTH=512, N_MELS=128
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

SR: int = 22050
N_FFT: int = 2048
HOP_LENGTH: int = 512
N_MELS: int = 128
CHIP_TYPES: list[str] = ["sid", "mod", "vgm", "ay"]


class SpectrogramDataset(Dataset[tuple[torch.Tensor, int]]):
    """PyTorch Dataset for chip-tune Mel-spectrograms.

    Loads pre-sliced segment wav files, converts to normalised Mel-spectrograms,
    and returns (spectrogram_tensor, chip_type_index) pairs.

    Args:
        segments_dir: Root directory containing {chip_type}/ subdirectories
                      and a metadata.json file.
        split: Dataset split — "train", "val", "test", or None for all.
        chip_filter: Optional list of chip types to include. When None all
                     types present in metadata are used.
        metadata_path: Explicit path to metadata JSON.
                       Defaults to segments_dir / "metadata.json".
    """

    def __init__(
        self,
        segments_dir: Path,
        split: Literal["train", "val", "test"] | None = "train",
        chip_filter: list[str] | None = None,
        metadata_path: Path | None = None,
        target_frames: int | None = 128,
    ) -> None:
        self.segments_dir = Path(segments_dir)
        self.split = split
        self.target_frames = target_frames

        meta_path = metadata_path or self.segments_dir / "metadata.json"
        with open(meta_path) as fh:
            meta = json.load(fh)

        self.global_min: float = meta["normalisation"]["min"]
        self.global_max: float = meta["normalisation"]["max"]
        self.chip_types: list[str] = meta["chip_types"]

        if split is None:
            all_paths: list[str] = []
            for paths in meta["splits"].values():
                all_paths.extend(paths)
        else:
            all_paths = meta["splits"][split]

        # Filter by chip type if requested.
        if chip_filter is not None:
            unknown = set(chip_filter) - set(self.chip_types)
            if unknown:
                raise ValueError(
                    f"Unknown chip types: {unknown}. "
                    f"Available: {self.chip_types}"
                )
            # Chip type is encoded in the first path component.
            all_paths = [
                p for p in all_paths if p.split("/")[0] in chip_filter
            ]

        self.files: list[Path] = [self.segments_dir / p for p in all_paths]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path = self.files[idx]

        # Chip type from parent directory name.
        chip_type = path.parent.name
        chip_idx = self.chip_types.index(chip_type)

        y, _ = librosa.load(str(path), sr=SR, mono=True)

        S = librosa.feature.melspectrogram(
            y=y, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
        )
        S_db = librosa.power_to_db(S, ref=np.max)

        # Normalise to [-1, 1] using dataset-wide statistics.
        S_norm = (
            2.0 * (S_db - self.global_min) / (self.global_max - self.global_min) - 1.0
        )

        # Shape: (1, N_MELS, T) — crop or pad to target_frames if set.
        tensor = torch.FloatTensor(S_norm).unsqueeze(0)
        if self.target_frames is not None:
            t = tensor.shape[2]
            if t > self.target_frames:
                start = (t - self.target_frames) // 2
                tensor = tensor[:, :, start : start + self.target_frames]
            elif t < self.target_frames:
                pad = self.target_frames - t
                tensor = torch.nn.functional.pad(tensor, (0, pad), value=-1.0)
        return tensor, chip_idx


def build_metadata(
    segments_dir: Path,
    chip_types: list[str] | None = None,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    balance: bool = True,
) -> dict[str, Any]:
    """Scan segment wav files, compute global stats, and build train/val/test splits.

    Splits are stratified by chip type. When balance=True, each chip type is
    capped to the smallest so no type dominates training. Normalisation stats
    are estimated from a random sample of up to 500 files.

    Args:
        segments_dir: Root directory containing {chip_type}/ subdirectories.
        chip_types: Chip types to include. Defaults to CHIP_TYPES.
        train_ratio: Fraction of files for training.
        val_ratio: Fraction of files for validation. Remainder goes to test.
        balance: Whether to balance chip types.

    Returns:
        Metadata dict (also written to segments_dir / "metadata.json").
    """
    segments_dir = Path(segments_dir)
    types_to_use = chip_types or CHIP_TYPES

    files_by_type: dict[str, list[Path]] = {}
    for chip_type in types_to_use:
        chip_dir = segments_dir / chip_type
        if chip_dir.exists():
            files_by_type[chip_type] = sorted(chip_dir.glob("*.wav"))
        else:
            files_by_type[chip_type] = []

    all_files = [f for files in files_by_type.values() for f in files]
    if not all_files:
        raise ValueError(f"No wav files found under {segments_dir}")

    if balance:
        non_empty = [len(f) for f in files_by_type.values() if f]
        cap = min(non_empty) if non_empty else 0
        for chip_type in files_by_type:
            if len(files_by_type[chip_type]) > cap:
                files_by_type[chip_type] = random.sample(
                    files_by_type[chip_type], cap
                )
        all_files = [f for files in files_by_type.values() for f in files]

    sample_size = min(500, len(all_files))
    sample = random.sample(all_files, sample_size)

    db_min_vals: list[float] = []
    db_max_vals: list[float] = []
    for path in sample:
        y, _ = librosa.load(str(path), sr=SR, mono=True)
        S = librosa.feature.melspectrogram(
            y=y, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
        )
        S_db = librosa.power_to_db(S, ref=np.max)
        db_min_vals.append(float(S_db.min()))
        db_max_vals.append(float(S_db.max()))

    global_min = float(np.min(db_min_vals))
    global_max = float(np.max(db_max_vals))

    present_types = [t for t in types_to_use if files_by_type.get(t)]
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for chip_type in present_types:
        files = files_by_type[chip_type]
        shuffled = files[:]
        random.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        for f in shuffled[:n_train]:
            splits["train"].append(str(f.relative_to(segments_dir)))
        for f in shuffled[n_train : n_train + n_val]:
            splits["val"].append(str(f.relative_to(segments_dir)))
        for f in shuffled[n_train + n_val :]:
            splits["test"].append(str(f.relative_to(segments_dir)))

    metadata: dict[str, Any] = {
        "normalisation": {"min": global_min, "max": global_max},
        "splits": splits,
        "chip_types": present_types,
    }

    out_path = segments_dir / "metadata.json"
    with open(out_path, "w") as fh:
        json.dump(metadata, fh, indent=2)

    return metadata


def get_dataloader(
    segments_dir: Path,
    split: Literal["train", "val", "test"] | None = "train",
    chip_filter: list[str] | None = None,
    batch_size: int = 32,
    num_workers: int = 4,
    shuffle: bool | None = None,
) -> DataLoader[tuple[torch.Tensor, int]]:
    """Create a DataLoader for the spectrogram dataset.

    Args:
        segments_dir: Root directory containing chip type subdirectories
                      and metadata.json.
        split: Dataset split to load.
        chip_filter: Optional list of chip types to include.
        batch_size: Samples per batch.
        num_workers: Dataloader worker processes.
        shuffle: Whether to shuffle. Defaults to True for train split.

    Returns:
        Configured DataLoader.
    """
    dataset = SpectrogramDataset(
        segments_dir=Path(segments_dir),
        split=split,
        chip_filter=chip_filter,
    )
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

import torch
from torch.utils.data import Dataset, Subset, random_split

from prism.schemas.melody import Melody
from prism.schemas.config import DataConfig
from prism.data.encoder import encode_notes, pad_or_truncate
from prism.data.labels import encode_analysis


class MelodyDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset wrapping validated melodies."""

    def __init__(self, melodies: list[Melody], config: DataConfig) -> None:
        self._notes: list[torch.Tensor] = [
            pad_or_truncate(encode_notes(m), config.max_seq_len) for m in melodies
        ]
        self._labels: list[torch.Tensor] = [
            encode_analysis(m.analysis) for m in melodies
        ]

    def __len__(self) -> int:
        return len(self._notes)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._notes[idx], self._labels[idx]


def train_val_split(
    dataset: MelodyDataset, config: DataConfig,
) -> tuple[Subset[tuple[torch.Tensor, torch.Tensor]], Subset[tuple[torch.Tensor, torch.Tensor]]]:
    """Reproducible train/val split using config.seed and config.train_ratio."""
    n = len(dataset)
    n_train = int(n * config.train_ratio)
    n_val = n - n_train
    generator = torch.Generator().manual_seed(config.seed)
    parts = random_split(dataset, [n_train, n_val], generator=generator)
    return parts[0], parts[1]

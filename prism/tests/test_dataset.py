from pathlib import Path

import torch

from prism.data.loader import load_melodies
from prism.data.dataset import MelodyDataset, train_val_split
from prism.schemas.config import DataConfig

_DATA_DIR = Path(__file__).parent / "fixtures"
_CONFIG = DataConfig(data_dir=_DATA_DIR)


def _make_dataset() -> MelodyDataset:
    return MelodyDataset(load_melodies(_DATA_DIR), _CONFIG)


def test_dataset_length() -> None:
    melodies = load_melodies(_DATA_DIR)
    dataset = MelodyDataset(melodies, _CONFIG)
    assert len(dataset) == len(melodies)


def test_item_shapes() -> None:
    dataset = _make_dataset()
    notes, labels = dataset[0]
    assert notes.shape == (128, 2)
    assert labels.ndim == 1


def test_split_reproducible() -> None:
    dataset = _make_dataset()
    train_a, val_a = train_val_split(dataset, _CONFIG)
    train_b, val_b = train_val_split(dataset, _CONFIG)
    assert list(train_a.indices) == list(train_b.indices)
    assert list(val_a.indices) == list(val_b.indices)


def test_split_no_overlap() -> None:
    dataset = _make_dataset()
    train_sub, val_sub = train_val_split(dataset, _CONFIG)
    train_set = set(train_sub.indices)
    val_set = set(val_sub.indices)
    assert train_set.isdisjoint(val_set)


def test_split_complete() -> None:
    dataset = _make_dataset()
    train_sub, val_sub = train_val_split(dataset, _CONFIG)
    assert len(train_sub) + len(val_sub) == len(dataset)

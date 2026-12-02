"""Tests for the VAE training loop."""

from datetime import datetime
from pathlib import Path

import torch

from prism.models.train import train, train_epoch
from prism.models.vae import MelodyVAE
from prism.schemas.config import DataConfig, TrainingConfig, VAEConfig
from prism.schemas.results import ExperimentResult

_DATA_DIR = Path(__file__).parent / "fixtures"

_FAST_TRAINING = TrainingConfig(
    latent_dim=16,
    hidden_dim=64,
    lr=1e-2,
    epochs=5,
    batch_size=8,
    kl_weight=0.1,
)
_FAST_DATA = DataConfig(data_dir=_DATA_DIR, max_seq_len=32)
_FAST_CONFIG = VAEConfig(training=_FAST_TRAINING, data=_FAST_DATA)


def test_loss_decreases_over_epochs() -> None:
    """Total loss should drop from first to last epoch on real melody data."""
    torch.manual_seed(42)
    result = train(_FAST_CONFIG)
    first = result.metrics[0].total_loss
    last = result.metrics[-1].total_loss
    assert last < first, f"Loss did not decrease: {first:.4f} → {last:.4f}"


def test_experiment_result_structure() -> None:
    """ExperimentResult must have correct types and expected epoch count."""
    result = train(VAEConfig(
        training=TrainingConfig(epochs=2, latent_dim=16, hidden_dim=32),
        data=_FAST_DATA,
    ))
    assert isinstance(result, ExperimentResult)
    assert len(result.metrics) == 2
    assert isinstance(result.config, TrainingConfig)
    assert isinstance(result.timestamp, datetime)
    # epoch index matches position
    for i, m in enumerate(result.metrics):
        assert m.epoch == i


def test_best_epoch_valid() -> None:
    """best_epoch must be a valid index into metrics."""
    result = train(VAEConfig(
        training=TrainingConfig(epochs=3, latent_dim=16, hidden_dim=32),
        data=_FAST_DATA,
    ))
    assert 0 <= result.best_epoch < 3
    best = result.metrics[result.best_epoch]
    assert all(best.total_loss <= m.total_loss for m in result.metrics), (
        "best_epoch does not point to the minimum total_loss"
    )


def test_eval_metrics_all_positive() -> None:
    """All loss components should be non-negative after one epoch."""
    result = train(VAEConfig(
        training=TrainingConfig(epochs=1, latent_dim=16, hidden_dim=32, kl_weight=0.1),
        data=_FAST_DATA,
    ))
    m = result.metrics[0]
    assert m.reconstruction_loss >= 0.0
    assert m.kl_loss >= 0.0
    assert m.total_loss >= 0.0


def test_train_epoch_standalone() -> None:
    """train_epoch should work directly with a DataLoader."""
    import torch.optim as optim
    from torch.utils.data import DataLoader

    from prism.data.dataset import MelodyDataset
    from prism.data.loader import load_melodies

    config = TrainingConfig(latent_dim=8, hidden_dim=32, lr=1e-2, kl_weight=0.1)
    data_config = DataConfig(data_dir=_DATA_DIR, max_seq_len=32)
    melodies = load_melodies(_DATA_DIR)
    dataset = MelodyDataset(melodies, data_config)
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        dataset, batch_size=4
    )
    model = MelodyVAE(input_dim=2, seq_len=32, config=config)
    optimizer = optim.Adam(model.parameters(), lr=1e-2)

    metrics = train_epoch(model, loader, optimizer, config, epoch=7)

    assert metrics.epoch == 7
    assert metrics.total_loss > 0.0

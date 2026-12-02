"""VAE training loop: single-epoch pass and full experiment run."""

from datetime import datetime

import torch
from torch.optim import Adam, Optimizer
from torch.utils.data import DataLoader

from prism.data.dataset import MelodyDataset
from prism.data.loader import load_melodies
from prism.models.vae import MelodyVAE
from prism.schemas.config import TrainingConfig, VAEConfig
from prism.schemas.results import EvalMetrics, ExperimentResult

_INPUT_DIM = 2  # (MIDI pitch, beat duration) per timestep


def train_epoch(
    model: MelodyVAE,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    optimizer: Optimizer,
    config: TrainingConfig,
    epoch: int = 0,
) -> EvalMetrics:
    """One pass over the DataLoader. Returns averaged EvalMetrics for the epoch."""
    model.train()
    total_recon = 0.0
    total_kl = 0.0
    total_loss = 0.0
    n_batches = 0

    for notes, _labels in loader:
        optimizer.zero_grad()
        reconstructed, mu, log_var = model(notes)
        loss, recon, kl = model.loss_components(notes, reconstructed, mu, log_var)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()

        total_recon += recon.item()
        total_kl += kl.item()
        total_loss += loss.item()
        n_batches += 1

    n = max(n_batches, 1)
    return EvalMetrics(
        reconstruction_loss=total_recon / n,
        kl_loss=total_kl / n,
        total_loss=total_loss / n,
        epoch=epoch,
    )


def train(config: VAEConfig) -> ExperimentResult:
    """Full training run. Builds model, dataset, and optimizer from config."""
    melodies = load_melodies(config.data.data_dir)
    if not melodies:
        raise ValueError(f"No valid melodies in {config.data.data_dir}")
    dataset = MelodyDataset(melodies, config.data)
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
    )

    model = MelodyVAE(
        input_dim=_INPUT_DIM,
        seq_len=config.data.max_seq_len,
        config=config.training,
    )
    optimizer = Adam(model.parameters(), lr=config.training.lr)

    all_metrics: list[EvalMetrics] = []
    best_epoch = 0
    best_loss = float("inf")

    for epoch in range(config.training.epochs):
        metrics = train_epoch(model, loader, optimizer, config.training, epoch)
        all_metrics.append(metrics)
        if metrics.total_loss < best_loss:
            best_loss = metrics.total_loss
            best_epoch = epoch

    return ExperimentResult(
        config=config.training,
        data_config=config.data,
        metrics=all_metrics,
        best_epoch=best_epoch,
        timestamp=datetime.now(),
    )

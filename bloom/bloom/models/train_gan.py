"""Vanilla GAN training loop with checkpoint support and chunked training.

CLI usage:
    python -m bloom.models.train_gan --data-dir _data/segments --epochs 50
    python -m bloom.models.train_gan --resume checkpoints/gan_epoch_010.pt --epochs 20

The training loop:
1. Trains discriminator on real + fake batches (BCE loss).
2. Trains generator to fool discriminator (BCE loss).
3. Saves checkpoints every --save-every epochs.
4. Generates sample spectrograms every --sample-every epochs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from bloom.data.spectrograms import SpectrogramDataset
from bloom.models.gan import SPEC_SIZE, Discriminator, Generator
from bloom.schemas.config import GANConfig


class TrainState(NamedTuple):
    """Mutable-free snapshot of training state between chunks."""

    epoch: int
    g_loss: float
    d_loss: float


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def _crop_or_pad(spec: torch.Tensor, target_size: int = SPEC_SIZE) -> torch.Tensor:
    """Centre-crop or zero-pad the time axis of a spectrogram to target_size.

    Args:
        spec: Tensor of shape (1, N_MELS, T).
        target_size: Target width (time frames).

    Returns:
        Tensor of shape (1, N_MELS, target_size).
    """
    t = spec.shape[-1]
    if t >= target_size:
        start = (t - target_size) // 2
        return spec[:, :, start : start + target_size]
    # Pad symmetrically with -1 (silence in normalised space).
    pad_total = target_size - t
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    return torch.nn.functional.pad(spec, (pad_left, pad_right), value=-1.0)


def _collate(
    batch: list[tuple[torch.Tensor, int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collate batch, cropping/padding each spectrogram to SPEC_SIZE.

    Returns:
        Tuple of (spectrograms, labels) with shapes
        (batch, 1, SPEC_SIZE, SPEC_SIZE) and (batch,).
    """
    specs = torch.stack([_crop_or_pad(s) for s, _ in batch])
    labels = torch.tensor([lbl for _, lbl in batch])
    return specs, labels


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: Path,
    epoch: int,
    generator: Generator,
    discriminator: Discriminator,
    g_optimizer: Adam,
    d_optimizer: Adam,
) -> None:
    """Save training checkpoint.

    Args:
        path: Destination .pt file.
        epoch: Completed epoch index (0-based).
        generator: Generator module.
        discriminator: Discriminator module.
        g_optimizer: Generator optimiser.
        d_optimizer: Discriminator optimiser.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "generator_state": generator.state_dict(),
            "discriminator_state": discriminator.state_dict(),
            "g_optimizer": g_optimizer.state_dict(),
            "d_optimizer": d_optimizer.state_dict(),
        },
        path,
    )


def load_checkpoint(
    path: Path,
    generator: Generator,
    discriminator: Discriminator,
    g_optimizer: Adam,
    d_optimizer: Adam,
    device: torch.device,
) -> int:
    """Load training checkpoint, returning the starting epoch.

    Args:
        path: Source .pt file.
        generator: Generator module to load weights into.
        discriminator: Discriminator module to load weights into.
        g_optimizer: Generator optimiser to restore.
        d_optimizer: Discriminator optimiser to restore.
        device: Device to map tensors onto.

    Returns:
        Next epoch to train (resumed epoch + 1).
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    generator.load_state_dict(ckpt["generator_state"])
    discriminator.load_state_dict(ckpt["discriminator_state"])
    g_optimizer.load_state_dict(ckpt["g_optimizer"])
    d_optimizer.load_state_dict(ckpt["d_optimizer"])
    return int(ckpt["epoch"]) + 1


# ---------------------------------------------------------------------------
# Sample generation
# ---------------------------------------------------------------------------

def generate_samples(
    generator: Generator,
    config: GANConfig,
    epoch: int,
    output_dir: Path,
) -> list[Path]:
    """Generate sample spectrograms and save them as .pt tensors.

    Args:
        generator: Trained generator.
        config: Training config.
        epoch: Current epoch (for file naming).
        output_dir: Directory to save samples.

    Returns:
        List of saved file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(config.device)
    generator.eval()
    saved: list[Path] = []
    with torch.no_grad():
        z = torch.randn(config.n_samples, config.latent_dim, device=device)
        samples = generator(z).cpu()  # (n, 1, 128, 128)
    for i, sample in enumerate(samples):
        path = output_dir / f"sample_epoch{epoch:04d}_{i:02d}.pt"
        torch.save(sample, path)
        saved.append(path)
    generator.train()
    return saved


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    config: GANConfig,
    start_epoch: int = 0,
    resume_path: Path | None = None,
) -> TrainState:
    """Train the vanilla GAN.

    Args:
        config: Training hyperparameters and paths.
        start_epoch: Override starting epoch (usually 0 or from checkpoint).
        resume_path: Path to a checkpoint file to resume from.

    Returns:
        Final TrainState after training completes.
    """
    device = torch.device(config.device)
    print(f"Device: {device}")

    # Build dataset + loader.
    dataset = SpectrogramDataset(
        segments_dir=config.data_dir,
        split="train",
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=_collate,
        pin_memory=device.type == "cuda",
    )

    # Models.
    generator = Generator(latent_dim=config.latent_dim).to(device)
    discriminator = Discriminator().to(device)

    # Optimisers.
    g_opt = Adam(generator.parameters(), lr=config.lr, betas=(0.5, 0.999))
    d_opt = Adam(discriminator.parameters(), lr=config.lr, betas=(0.5, 0.999))

    # Resume.
    epoch_start = start_epoch
    if resume_path is not None:
        epoch_start = load_checkpoint(
            resume_path, generator, discriminator, g_opt, d_opt, device
        )
        print(f"Resumed from {resume_path}, starting epoch {epoch_start}")

    criterion = nn.BCELoss()
    epoch_end = epoch_start + config.epochs
    g_loss_last = 0.0
    d_loss_last = 0.0

    for epoch in range(epoch_start, epoch_end):
        g_loss_sum = 0.0
        d_loss_sum = 0.0

        for real_specs, _ in loader:
            batch = real_specs.size(0)
            real_specs = real_specs.to(device)

            real_labels = torch.ones(batch, 1, device=device)
            fake_labels = torch.zeros(batch, 1, device=device)

            # --- Discriminator step ---
            z = torch.randn(batch, config.latent_dim, device=device)
            fake_specs = generator(z).detach()

            d_real = discriminator(real_specs)
            d_fake = discriminator(fake_specs)
            d_loss = criterion(d_real, real_labels) + criterion(d_fake, fake_labels)

            d_opt.zero_grad()
            d_loss.backward()
            d_opt.step()

            # --- Generator step ---
            z = torch.randn(batch, config.latent_dim, device=device)
            fake_specs = generator(z)
            d_fake = discriminator(fake_specs)
            g_loss = criterion(d_fake, real_labels)

            g_opt.zero_grad()
            g_loss.backward()
            g_opt.step()

            g_loss_sum += g_loss.item()
            d_loss_sum += d_loss.item()

        n_batches = len(loader)
        g_loss_last = g_loss_sum / max(n_batches, 1)
        d_loss_last = d_loss_sum / max(n_batches, 1)

        print(
            f"Epoch [{epoch + 1}/{epoch_end}] "
            f"G: {g_loss_last:.4f}  D: {d_loss_last:.4f}"
        )

        # Save checkpoint.
        if (epoch + 1) % config.save_every == 0 or epoch + 1 == epoch_end:
            ckpt_path = config.checkpoint_dir / f"gan_epoch_{epoch + 1:04d}.pt"
            save_checkpoint(ckpt_path, epoch, generator, discriminator, g_opt, d_opt)
            print(f"Saved checkpoint: {ckpt_path}")

        # Generate samples.
        if (epoch + 1) % config.sample_every == 0 or epoch + 1 == epoch_end:
            samples_dir = config.checkpoint_dir / "samples"
            saved = generate_samples(generator, config, epoch + 1, samples_dir)
            print(f"Generated {len(saved)} samples → {samples_dir}")

    return TrainState(
        epoch=epoch_end - 1,
        g_loss=g_loss_last,
        d_loss=d_loss_last,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train vanilla GAN on spectrograms")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path("_data/segments"),
        help="Root directory containing chip-type subdirs + metadata.json",
    )
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Directory for saving checkpoints",
    )
    p.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to a .pt checkpoint to resume from",
    )
    p.add_argument("--epochs", type=int, default=50, help="Epochs to train")
    p.add_argument("--batch-size", type=int, default=32, help="Batch size")
    p.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    p.add_argument("--latent-dim", type=int, default=100, help="Latent dimension")
    p.add_argument("--save-every", type=int, default=5, help="Save checkpoint every N epochs")
    p.add_argument("--sample-every", type=int, default=10, help="Generate samples every N epochs")
    p.add_argument("--n-samples", type=int, default=4, help="Samples to generate per step")
    p.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    return p


def main(argv: list[str] | None = None) -> None:
    """Entry point for CLI training."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    device_str = "mps" if torch.backends.mps.is_available() else "cpu"

    config = GANConfig(
        lr=args.lr,
        batch_size=args.batch_size,
        latent_dim=args.latent_dim,
        epochs=args.epochs,
        device=device_str,
        checkpoint_dir=args.checkpoint_dir,
        data_dir=args.data_dir,
        num_workers=args.num_workers,
        save_every=args.save_every,
        sample_every=args.sample_every,
        n_samples=args.n_samples,
    )

    state = train(config, resume_path=args.resume)
    print(f"Training complete. Final G: {state.g_loss:.4f}  D: {state.d_loss:.4f}")


if __name__ == "__main__":
    main()

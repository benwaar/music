"""Pix2pix training loop for paired spectrogram translation.

CLI usage:
    python -m bloom.models.train_pix2pix \\
        --data-dir data/paired_spectrograms --epochs 50
    python -m bloom.models.train_pix2pix \\
        --resume checkpoints/pix2pix/pix2pix_epoch_010.pt --epochs 20

The training loop:
1. Discriminator step:
   - D(source, target_real) → patch labels 1 (real)
   - D(source, G(source).detach()) → patch labels 0 (fake)
   - d_loss = (BCE_real + BCE_fake) / 2
2. Generator step:
   - g_adv  = BCE(D(source, G(source)), 1)   — fool discriminator
   - g_l1   = L1(G(source), target) * lambda_l1  — reconstruction fidelity
   - g_loss = g_adv + g_l1
3. Saves checkpoints every --save-every epochs.
4. Generates (source, translated) sample pairs every --sample-every epochs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Adam
from torch.utils.data import DataLoader

from bloom.data.paired import PairedSpectrogramDataset
from bloom.models.pix2pix import PATCH_SIZE, PatchGANDiscriminator, UNetGenerator
from bloom.schemas.config import Pix2PixConfig


class Pix2PixTrainState(NamedTuple):
    """Immutable snapshot of pix2pix training state after a chunk."""

    epoch: int
    g_loss: float
    d_loss: float


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


def save_checkpoint(
    path: Path,
    epoch: int,
    generator: UNetGenerator,
    discriminator: PatchGANDiscriminator,
    g_optimizer: Adam,
    d_optimizer: Adam,
) -> None:
    """Save pix2pix training checkpoint.

    Args:
        path: Destination .pt file.
        epoch: Completed epoch index (0-based).
        generator: UNetGenerator module.
        discriminator: PatchGANDiscriminator module.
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
    generator: UNetGenerator,
    discriminator: PatchGANDiscriminator,
    g_optimizer: Adam,
    d_optimizer: Adam,
    device: torch.device,
) -> int:
    """Load pix2pix checkpoint, returning the next epoch to train.

    Args:
        path: Source .pt file.
        generator: Generator module to load weights into.
        discriminator: Discriminator module to load weights into.
        g_optimizer: Generator optimiser to restore.
        d_optimizer: Discriminator optimiser to restore.
        device: Device to map tensors onto.

    Returns:
        Next epoch to train (resumed_epoch + 1).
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
    generator: UNetGenerator,
    loader: DataLoader[tuple[Tensor, Tensor]],
    epoch: int,
    samples_dir: Path,
    n_samples: int,
    device: torch.device,
) -> list[Path]:
    """Generate (source, translated) spectrogram pairs and save to disk.

    Args:
        generator: Trained generator.
        loader: Paired dataloader (used to fetch real source spectrograms).
        epoch: Current epoch (used in filename).
        samples_dir: Directory to write sample .pt files.
        n_samples: Number of pairs to save.
        device: Computation device.

    Returns:
        List of saved file paths.
    """
    samples_dir.mkdir(parents=True, exist_ok=True)
    generator.eval()
    saved: list[Path] = []

    with torch.no_grad():
        for i, (source, _target) in enumerate(loader):
            if i >= n_samples:
                break
            source = source.to(device)
            translated = generator(source)
            pair = torch.stack(
                [source[0].cpu(), translated[0].cpu()], dim=0
            )  # (2, 1, H, W)
            out_path = samples_dir / f"pair_epoch{epoch:04d}_{i:02d}.pt"
            torch.save(pair, out_path)
            saved.append(out_path)

    generator.train()
    return saved


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(
    config: Pix2PixConfig,
    start_epoch: int = 0,
    resume_path: Path | None = None,
) -> Pix2PixTrainState:
    """Train pix2pix on paired spectrograms.

    Args:
        config: Training hyperparameters and paths.
        start_epoch: Override starting epoch (usually 0 or from checkpoint).
        resume_path: Path to a checkpoint file to resume from.

    Returns:
        Final Pix2PixTrainState after training completes.
    """
    device = torch.device(config.device)
    print(f"Device: {device}")
    print(f"lambda_l1={config.lambda_l1}")

    # Dataset + loader.
    dataset = PairedSpectrogramDataset(
        data_dir=config.data_dir,
        split="train",
    )
    loader: DataLoader[tuple[Tensor, Tensor]] = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
    )

    # Models.
    generator = UNetGenerator().to(device)
    discriminator = PatchGANDiscriminator().to(device)

    # Optimisers — pix2pix paper uses Adam with betas=(0.5, 0.999).
    g_opt = Adam(generator.parameters(), lr=config.lr, betas=(0.5, 0.999))
    d_opt = Adam(discriminator.parameters(), lr=config.lr, betas=(0.5, 0.999))

    # Loss functions.
    bce = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()

    # Resume from checkpoint if provided.
    epoch_start = start_epoch
    if resume_path is not None:
        epoch_start = load_checkpoint(
            resume_path, generator, discriminator, g_opt, d_opt, device
        )
        print(f"Resumed from {resume_path}, starting epoch {epoch_start}")

    epoch_end = epoch_start + config.epochs
    g_loss_last = 0.0
    d_loss_last = 0.0

    for epoch in range(epoch_start, epoch_end):
        g_loss_sum = 0.0
        d_loss_sum = 0.0

        for source, target_real in loader:
            source = source.to(device)
            target_real = target_real.to(device)
            batch = source.size(0)

            # --- Discriminator step ---
            fake = generator(source).detach()

            # Patch label tensors — same spatial size as discriminator output.
            real_labels = torch.ones(batch, 1, PATCH_SIZE, PATCH_SIZE, device=device)
            fake_labels = torch.zeros(batch, 1, PATCH_SIZE, PATCH_SIZE, device=device)

            d_real = discriminator(source, target_real)
            d_fake = discriminator(source, fake)

            d_loss_real = bce(d_real, real_labels)
            d_loss_fake = bce(d_fake, fake_labels)
            d_loss_val = (d_loss_real + d_loss_fake) * 0.5

            d_opt.zero_grad()
            d_loss_val.backward()
            d_opt.step()

            d_loss_sum += d_loss_val.item()

            # --- Generator step ---
            fake = generator(source)
            d_fake_g = discriminator(source, fake)

            g_adv = bce(d_fake_g, real_labels)
            g_l1 = l1(fake, target_real) * config.lambda_l1
            g_loss_val: Tensor = g_adv + g_l1

            g_opt.zero_grad()
            g_loss_val.backward()  # type: ignore[no-untyped-call]
            g_opt.step()

            g_loss_sum += g_loss_val.item()

        n_batches = max(len(loader), 1)
        d_loss_last = d_loss_sum / n_batches
        g_loss_last = g_loss_sum / n_batches

        print(
            f"Epoch [{epoch + 1}/{epoch_end}] "
            f"G: {g_loss_last:.4f}  D: {d_loss_last:.4f}"
        )

        # Save checkpoint.
        if (epoch + 1) % config.save_every == 0 or epoch + 1 == epoch_end:
            ckpt_path = config.checkpoint_dir / f"pix2pix_epoch_{epoch + 1:04d}.pt"
            save_checkpoint(ckpt_path, epoch, generator, discriminator, g_opt, d_opt)
            print(f"Saved checkpoint: {ckpt_path}")

        # Generate sample pairs.
        if (epoch + 1) % config.sample_every == 0 or epoch + 1 == epoch_end:
            samples_dir = config.checkpoint_dir / "samples"
            saved = generate_samples(
                generator, loader, epoch + 1, samples_dir,
                config.n_samples, device,
            )
            print(f"Generated {len(saved)} sample pairs → {samples_dir}")

    return Pix2PixTrainState(
        epoch=epoch_end - 1,
        g_loss=g_loss_last,
        d_loss=d_loss_last,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train pix2pix on paired spectrograms")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/paired_spectrograms"),
        help="Root directory with paired chip-type subdirs + metadata_paired.json",
    )
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints/pix2pix"),
        help="Directory for saving checkpoints",
    )
    p.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to a .pt checkpoint to resume from",
    )
    p.add_argument("--epochs", type=int, default=50, help="Epochs to train")
    p.add_argument("--batch-size", type=int, default=1, help="Batch size")
    p.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    p.add_argument(
        "--lambda-l1", type=float, default=100.0, help="L1 reconstruction loss weight"
    )
    p.add_argument("--source-chip", type=str, default="sid", help="Source chip type")
    p.add_argument("--target-chip", type=str, default="mod", help="Target chip type")
    p.add_argument("--save-every", type=int, default=5, help="Save checkpoint every N epochs")
    p.add_argument(
        "--sample-every", type=int, default=10, help="Generate samples every N epochs"
    )
    p.add_argument("--n-samples", type=int, default=4, help="Sample pairs per step")
    p.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    return p


def main(argv: list[str] | None = None) -> None:
    """Entry point for CLI training."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    device_str = "mps" if torch.backends.mps.is_available() else "cpu"

    config = Pix2PixConfig(
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        device=device_str,
        lambda_l1=args.lambda_l1,
        checkpoint_dir=args.checkpoint_dir,
        data_dir=args.data_dir,
        source_chip=args.source_chip,
        target_chip=args.target_chip,
        num_workers=args.num_workers,
        save_every=args.save_every,
        sample_every=args.sample_every,
        n_samples=args.n_samples,
    )

    state = train(config, resume_path=args.resume)
    print(f"Training complete. Final G: {state.g_loss:.4f}  D: {state.d_loss:.4f}")


if __name__ == "__main__":
    main()

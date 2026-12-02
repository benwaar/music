"""WGAN-GP training loop with checkpoint support and chunked training.

CLI usage:
    python -m bloom.models.train_wgan --data-dir _data/segments --epochs 50
    python -m bloom.models.train_wgan --resume checkpoints/wgan/wgan_epoch_010.pt --epochs 20

The training loop:
1. Critic trains n_critic times per generator step (default 5).
2. Critic loss = -E[C(real)] + E[C(fake)] + lambda_gp * gradient_penalty.
3. Generator loss = -E[C(fake)].
4. Adam with betas=(0.0, 0.9) as per WGAN-GP paper.
5. Saves checkpoints every --save-every epochs.
6. Generates sample spectrograms every --sample-every epochs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from bloom.data.spectrograms import SpectrogramDataset
from bloom.models.gan import SPEC_SIZE, Generator
from bloom.models.train_gan import _collate, generate_samples
from bloom.models.wgan import Critic, compute_gradient_penalty, critic_loss, generator_loss
from bloom.schemas.config import GANConfig


class WGANTrainState(NamedTuple):
    """Mutable-free snapshot of WGAN training state between chunks."""

    epoch: int
    g_loss: float
    c_loss: float


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: Path,
    epoch: int,
    generator: Generator,
    critic: Critic,
    g_optimizer: Adam,
    c_optimizer: Adam,
) -> None:
    """Save WGAN-GP training checkpoint.

    Uses the same key schema as vanilla GAN — critic_state replaces
    discriminator_state so a single loader handles both models.

    Args:
        path: Destination .pt file.
        epoch: Completed epoch index (0-based).
        generator: Generator module.
        critic: Critic module.
        g_optimizer: Generator optimiser.
        c_optimizer: Critic optimiser.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "generator_state": generator.state_dict(),
            "critic_state": critic.state_dict(),
            "g_optimizer": g_optimizer.state_dict(),
            "c_optimizer": c_optimizer.state_dict(),
        },
        path,
    )


def load_checkpoint(
    path: Path,
    generator: Generator,
    critic: Critic,
    g_optimizer: Adam,
    c_optimizer: Adam,
    device: torch.device,
) -> int:
    """Load WGAN-GP training checkpoint, returning the starting epoch.

    Args:
        path: Source .pt file.
        generator: Generator module to load weights into.
        critic: Critic module to load weights into.
        g_optimizer: Generator optimiser to restore.
        c_optimizer: Critic optimiser to restore.
        device: Device to map tensors onto.

    Returns:
        Next epoch to train (resumed epoch + 1).
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    generator.load_state_dict(ckpt["generator_state"])
    critic.load_state_dict(ckpt["critic_state"])
    g_optimizer.load_state_dict(ckpt["g_optimizer"])
    c_optimizer.load_state_dict(ckpt["c_optimizer"])
    return int(ckpt["epoch"]) + 1


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    config: GANConfig,
    n_critic: int = 5,
    lambda_gp: float = 10.0,
    start_epoch: int = 0,
    resume_path: Path | None = None,
) -> WGANTrainState:
    """Train the WGAN-GP.

    Args:
        config: Training hyperparameters and paths.
        n_critic: Critic updates per generator update (default 5).
        lambda_gp: Gradient penalty weight (default 10).
        start_epoch: Override starting epoch (usually 0 or from checkpoint).
        resume_path: Path to a checkpoint file to resume from.

    Returns:
        Final WGANTrainState after training completes.
    """
    device = torch.device(config.device)
    print(f"Device: {device}")
    print(f"n_critic={n_critic}  lambda_gp={lambda_gp}")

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
    critic = Critic().to(device)

    # WGAN-GP paper recommends Adam with betas=(0.0, 0.9).
    g_opt = Adam(generator.parameters(), lr=config.lr, betas=(0.0, 0.9))
    c_opt = Adam(critic.parameters(), lr=config.lr, betas=(0.0, 0.9))

    # Resume.
    epoch_start = start_epoch
    if resume_path is not None:
        epoch_start = load_checkpoint(
            resume_path, generator, critic, g_opt, c_opt, device
        )
        print(f"Resumed from {resume_path}, starting epoch {epoch_start}")

    epoch_end = epoch_start + config.epochs
    g_loss_last = 0.0
    c_loss_last = 0.0

    for epoch in range(epoch_start, epoch_end):
        g_loss_sum = 0.0
        c_loss_sum = 0.0
        g_steps = 0

        for batch_idx, (real_specs, _) in enumerate(loader):
            batch = real_specs.size(0)
            real_specs = real_specs.to(device)

            # --- Critic step ---
            z = torch.randn(batch, config.latent_dim, device=device)
            fake_specs = generator(z).detach()

            gp = compute_gradient_penalty(critic, real_specs, fake_specs, device)
            c_real = critic(real_specs)
            c_fake = critic(fake_specs)
            c_loss_val = critic_loss(c_real, c_fake, gp, lambda_gp)

            c_opt.zero_grad()
            c_loss_val.backward()  # type: ignore[no-untyped-call]
            c_opt.step()

            c_loss_sum += c_loss_val.item()

            # --- Generator step (every n_critic batches) ---
            if (batch_idx + 1) % n_critic == 0:
                z = torch.randn(batch, config.latent_dim, device=device)
                fake_specs = generator(z)
                c_fake_g = critic(fake_specs)
                g_loss_val = generator_loss(c_fake_g)

                g_opt.zero_grad()
                g_loss_val.backward()  # type: ignore[no-untyped-call]
                g_opt.step()

                g_loss_sum += g_loss_val.item()
                g_steps += 1

        n_batches = len(loader)
        c_loss_last = c_loss_sum / max(n_batches, 1)
        g_loss_last = g_loss_sum / max(g_steps, 1)

        print(
            f"Epoch [{epoch + 1}/{epoch_end}] "
            f"G: {g_loss_last:.4f}  C: {c_loss_last:.4f}"
        )

        # Save checkpoint.
        if (epoch + 1) % config.save_every == 0 or epoch + 1 == epoch_end:
            ckpt_path = config.checkpoint_dir / f"wgan_epoch_{epoch + 1:04d}.pt"
            save_checkpoint(ckpt_path, epoch, generator, critic, g_opt, c_opt)
            print(f"Saved checkpoint: {ckpt_path}")

        # Generate samples.
        if (epoch + 1) % config.sample_every == 0 or epoch + 1 == epoch_end:
            samples_dir = config.checkpoint_dir / "samples"
            saved = generate_samples(generator, config, epoch + 1, samples_dir)
            print(f"Generated {len(saved)} samples → {samples_dir}")

    return WGANTrainState(
        epoch=epoch_end - 1,
        g_loss=g_loss_last,
        c_loss=c_loss_last,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train WGAN-GP on spectrograms")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path("_data/segments"),
        help="Root directory containing chip-type subdirs + metadata.json",
    )
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints/wgan"),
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
    p.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    p.add_argument("--latent-dim", type=int, default=100, help="Latent dimension")
    p.add_argument("--n-critic", type=int, default=5, help="Critic steps per generator step")
    p.add_argument("--lambda-gp", type=float, default=10.0, help="Gradient penalty weight")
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

    state = train(config, n_critic=args.n_critic, lambda_gp=args.lambda_gp,
                  resume_path=args.resume)
    print(f"Training complete. Final G: {state.g_loss:.4f}  C: {state.c_loss:.4f}")


if __name__ == "__main__":
    main()

"""CycleGAN training loop with checkpoint support and chunked training.

CLI usage:
    python -m bloom.models.train_cyclegan --data-dir _data/segments --epochs 200
    python -m bloom.models.train_cyclegan --resume checkpoints/cyclegan/cyclegan_epoch_100.pt \\
        --epochs 50

The training loop per step:
1. Sample real_A (SID) and real_B (MOD) from independent DataLoaders.
2. Train generators G_AB and G_BA:
   - Adversarial loss: D_B(G_AB(A)) → 1, D_A(G_BA(B)) → 1 (LSGAN MSE).
   - Cycle loss: ||G_BA(G_AB(A)) - A||₁ × λ_cycle + ||G_AB(G_BA(B)) - B||₁ × λ_cycle.
   - Identity loss (optional): ||G_AB(B) - B||₁ × λ_identity + ||G_BA(A) - A||₁ × λ_identity.
3. Train discriminators D_A and D_B independently.
4. Linear LR decay to zero from decay_epoch onward.
5. Checkpoint saves all four model + optimiser states.

History buffer (ReplayBuffer) for discriminators stabilises training by mixing
recently generated fakes with the current batch.
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from bloom.data.spectrograms import SpectrogramDataset
from bloom.models.cyclegan import (
    Generator,
    PatchDiscriminator,
    adversarial_loss,
    cycle_consistency_loss,
    identity_loss,
)
from bloom.schemas.config import CycleGANConfig


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------


class ReplayBuffer:
    """Fixed-size FIFO buffer that returns a mix of old and current fakes.

    With probability 0.5 returns a stored image; otherwise returns the current
    image (and stores it).  Caps at max_size items.

    Args:
        max_size: Maximum number of images to store (default 50).
    """

    def __init__(self, max_size: int = 50) -> None:
        self.max_size = max_size
        self.data: list[Tensor] = []

    def push_and_pop(self, images: Tensor) -> Tensor:
        """Push a batch, return a mixed batch from buffer + current.

        Args:
            images: Generated batch, shape (batch, C, H, W).

        Returns:
            Mixed batch of the same shape.
        """
        out: list[Tensor] = []
        for img in images:
            img = img.unsqueeze(0)  # (1, C, H, W)
            if len(self.data) < self.max_size:
                self.data.append(img)
                out.append(img)
            elif random.random() > 0.5:
                idx = random.randint(0, self.max_size - 1)
                returned = self.data[idx].clone()
                self.data[idx] = img
                out.append(returned)
            else:
                out.append(img)
        return torch.cat(out, dim=0)


# ---------------------------------------------------------------------------
# LR scheduler factory
# ---------------------------------------------------------------------------


def make_lr_lambda(total_epochs: int, decay_epoch: int) -> Callable[[int], float]:
    """Return a lambda for LambdaLR that holds LR until decay_epoch then decays.

    Args:
        total_epochs: Total training epochs.
        decay_epoch: Epoch from which LR decays linearly to 0.

    Returns:
        A callable(epoch) → float multiplier.
    """
    def lr_lambda(epoch: int) -> float:
        if epoch < decay_epoch:
            return 1.0
        decay_steps = total_epochs - decay_epoch
        if decay_steps <= 0:
            return 0.0
        return max(0.0, 1.0 - (epoch - decay_epoch) / decay_steps)
    return lr_lambda


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


def save_checkpoint(
    path: Path,
    epoch: int,
    g_ab: Generator,
    g_ba: Generator,
    d_a: PatchDiscriminator,
    d_b: PatchDiscriminator,
    opt_g: Adam,
    opt_d_a: Adam,
    opt_d_b: Adam,
    config: CycleGANConfig,
) -> None:
    """Save CycleGAN checkpoint — all four models and three optimisers.

    Args:
        path: Destination .pt file.
        epoch: Completed epoch index (0-based).
        g_ab: Generator SID→MOD.
        g_ba: Generator MOD→SID.
        d_a: Discriminator for domain A (SID).
        d_b: Discriminator for domain B (MOD).
        opt_g: Shared generator optimiser.
        opt_d_a: Discriminator A optimiser.
        opt_d_b: Discriminator B optimiser.
        config: Config snapshot stored in checkpoint.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "g_ab_state": g_ab.state_dict(),
            "g_ba_state": g_ba.state_dict(),
            "d_a_state": d_a.state_dict(),
            "d_b_state": d_b.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_d_a": opt_d_a.state_dict(),
            "opt_d_b": opt_d_b.state_dict(),
            "config": config.model_dump(),
        },
        path,
    )


def load_checkpoint(
    path: Path,
    g_ab: Generator,
    g_ba: Generator,
    d_a: PatchDiscriminator,
    d_b: PatchDiscriminator,
    opt_g: Adam,
    opt_d_a: Adam,
    opt_d_b: Adam,
    device: torch.device,
) -> int:
    """Load CycleGAN checkpoint, returning the next epoch to train.

    Args:
        path: Source .pt file.
        g_ab, g_ba: Generator modules to restore.
        d_a, d_b: Discriminator modules to restore.
        opt_g, opt_d_a, opt_d_b: Optimisers to restore.
        device: Device to map tensors onto.

    Returns:
        Next epoch index (resumed epoch + 1).
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    g_ab.load_state_dict(ckpt["g_ab_state"])
    g_ba.load_state_dict(ckpt["g_ba_state"])
    d_a.load_state_dict(ckpt["d_a_state"])
    d_b.load_state_dict(ckpt["d_b_state"])
    opt_g.load_state_dict(ckpt["opt_g"])
    opt_d_a.load_state_dict(ckpt["opt_d_a"])
    opt_d_b.load_state_dict(ckpt["opt_d_b"])
    resumed_epoch: int = ckpt["epoch"]
    print(f"Resumed from epoch {resumed_epoch}")
    return resumed_epoch + 1


# ---------------------------------------------------------------------------
# Sample generation
# ---------------------------------------------------------------------------


def generate_and_save_samples(
    g_ab: Generator,
    g_ba: Generator,
    loader_a: DataLoader[tuple[Tensor, int]],
    loader_b: DataLoader[tuple[Tensor, int]],
    samples_dir: Path,
    epoch: int,
    n_samples: int,
    device: torch.device,
) -> None:
    """Generate SID→MOD and MOD→SID translation samples and save as tensors.

    Args:
        g_ab: Trained G_AB generator.
        g_ba: Trained G_BA generator.
        loader_a: DataLoader for domain A.
        loader_b: DataLoader for domain B.
        samples_dir: Directory to write sample .pt files.
        epoch: Current epoch (used in filename).
        n_samples: Number of pairs to generate.
        device: Computation device.
    """
    samples_dir.mkdir(parents=True, exist_ok=True)
    g_ab.eval()
    g_ba.eval()

    with torch.no_grad():
        # SID → MOD samples
        real_a, _ = next(iter(loader_a))
        real_a = real_a[:n_samples].to(device)
        fake_b = g_ab(real_a)
        torch.save(fake_b.cpu(), samples_dir / f"sid_to_mod_epoch_{epoch:04d}.pt")
        torch.save(real_a.cpu(), samples_dir / f"sid_real_epoch_{epoch:04d}.pt")

        # MOD → SID samples
        real_b, _ = next(iter(loader_b))
        real_b = real_b[:n_samples].to(device)
        fake_a = g_ba(real_b)
        torch.save(fake_a.cpu(), samples_dir / f"mod_to_sid_epoch_{epoch:04d}.pt")
        torch.save(real_b.cpu(), samples_dir / f"mod_real_epoch_{epoch:04d}.pt")

    g_ab.train()
    g_ba.train()
    print(f"  Samples saved to {samples_dir}")


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(config: CycleGANConfig, resume: Path | None = None) -> None:
    """Run the CycleGAN training loop.

    Args:
        config: Fully populated CycleGANConfig.
        resume: Optional path to a checkpoint .pt file to resume from.
    """
    device = torch.device(config.device)
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = config.checkpoint_dir / "samples"

    # --- Models ---
    g_ab = Generator(n_residual=config.n_residual).to(device)
    g_ba = Generator(n_residual=config.n_residual).to(device)
    d_a = PatchDiscriminator().to(device)
    d_b = PatchDiscriminator().to(device)

    # --- Optimisers (single shared opt for both generators, two for discs) ---
    opt_g = Adam(
        list(g_ab.parameters()) + list(g_ba.parameters()),
        lr=config.lr, betas=(config.beta1, 0.999),
    )
    opt_d_a = Adam(d_a.parameters(), lr=config.lr, betas=(config.beta1, 0.999))
    opt_d_b = Adam(d_b.parameters(), lr=config.lr, betas=(config.beta1, 0.999))

    # --- Resume ---
    start_epoch = 0
    if resume is not None:
        start_epoch = load_checkpoint(
            resume, g_ab, g_ba, d_a, d_b, opt_g, opt_d_a, opt_d_b, device
        )

    total_epochs = start_epoch + config.epochs

    # --- LR schedulers ---
    lr_fn = make_lr_lambda(total_epochs, config.decay_epoch)
    sched_g = LambdaLR(opt_g, lr_lambda=lr_fn, last_epoch=start_epoch - 1)  # type: ignore[arg-type]
    sched_d_a = LambdaLR(opt_d_a, lr_lambda=lr_fn, last_epoch=start_epoch - 1)  # type: ignore[arg-type]
    sched_d_b = LambdaLR(opt_d_b, lr_lambda=lr_fn, last_epoch=start_epoch - 1)  # type: ignore[arg-type]

    # --- Data ---
    def make_loader(chip: str) -> DataLoader[tuple[Tensor, int]]:
        ds = SpectrogramDataset(
            segments_dir=config.data_dir,
            split="train",
            chip_filter=[chip],
        )
        return DataLoader(
            ds,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            drop_last=True,
            pin_memory=device.type == "cuda",
        )

    loader_a = make_loader(config.chip_a)
    loader_b = make_loader(config.chip_b)

    # Replay buffers for discriminator training.
    buf_a = ReplayBuffer()
    buf_b = ReplayBuffer()

    print(f"CycleGAN training: {config.chip_a} ↔ {config.chip_b}")
    print(f"  Epochs {start_epoch + 1}–{total_epochs} on {device}")
    print(f"  λ_cycle={config.lambda_cycle}, λ_identity={config.lambda_identity}")
    print(f"  Checkpoint: {config.checkpoint_dir}")

    for epoch in range(start_epoch, total_epochs):
        ep_g_loss = 0.0
        ep_d_loss = 0.0
        n_batches = 0

        # Zip the two loaders — shorter one determines epoch length.
        for (real_a, _), (real_b, _) in zip(loader_a, loader_b):
            real_a = real_a.to(device)
            real_b = real_b.to(device)

            # ========== Train Generators ==========
            opt_g.zero_grad()

            # Adversarial
            fake_b = g_ab(real_a)
            fake_a = g_ba(real_b)
            loss_adv_ab = adversarial_loss(d_b(fake_b), target_is_real=True)
            loss_adv_ba = adversarial_loss(d_a(fake_a), target_is_real=True)

            # Cycle consistency
            rec_a = g_ba(fake_b)   # G_BA(G_AB(A))
            rec_b = g_ab(fake_a)   # G_AB(G_BA(B))
            loss_cycle = (
                cycle_consistency_loss(rec_a, real_a)
                + cycle_consistency_loss(rec_b, real_b)
            ) * config.lambda_cycle

            # Identity (optional)
            loss_ident = torch.zeros(1, device=device)
            if config.lambda_identity > 0.0:
                ident_b = g_ab(real_b)   # G_AB should leave B unchanged
                ident_a = g_ba(real_a)   # G_BA should leave A unchanged
                loss_ident = (
                    identity_loss(ident_b, real_b)
                    + identity_loss(ident_a, real_a)
                ) * config.lambda_identity

            g_total = loss_adv_ab + loss_adv_ba + loss_cycle + loss_ident
            g_total.backward()  # type: ignore[no-untyped-call]
            opt_g.step()

            # ========== Train Discriminators ==========
            # D_A
            opt_d_a.zero_grad()
            real_pred_a = d_a(real_a)
            fake_a_buf = buf_a.push_and_pop(fake_a.detach())
            fake_pred_a = d_a(fake_a_buf)
            d_a_loss = (
                adversarial_loss(real_pred_a, target_is_real=True)
                + adversarial_loss(fake_pred_a, target_is_real=False)
            ) * 0.5
            d_a_loss.backward()  # type: ignore[no-untyped-call]
            opt_d_a.step()

            # D_B
            opt_d_b.zero_grad()
            real_pred_b = d_b(real_b)
            fake_b_buf = buf_b.push_and_pop(fake_b.detach())
            fake_pred_b = d_b(fake_b_buf)
            d_b_loss = (
                adversarial_loss(real_pred_b, target_is_real=True)
                + adversarial_loss(fake_pred_b, target_is_real=False)
            ) * 0.5
            d_b_loss.backward()  # type: ignore[no-untyped-call]
            opt_d_b.step()

            ep_g_loss += g_total.item()
            ep_d_loss += (d_a_loss.item() + d_b_loss.item())
            n_batches += 1

            if n_batches % 100 == 0:
                print(
                    f"  [{epoch + 1}/{total_epochs}] batch {n_batches} "
                    f"G={ep_g_loss / n_batches:.4f} D={ep_d_loss / n_batches:.4f}",
                    flush=True,
                )

        # --- Epoch end ---
        avg_g = ep_g_loss / max(n_batches, 1)
        avg_d = ep_d_loss / max(n_batches, 1)

        sched_g.step()
        sched_d_a.step()
        sched_d_b.step()

        print(
            f"Epoch [{epoch + 1}/{total_epochs}] "
            f"G={avg_g:.4f} D={avg_d:.4f} "
            f"lr={opt_g.param_groups[0]['lr']:.2e}"
        )

        # --- Checkpoint ---
        if (epoch + 1) % config.save_every == 0 or epoch + 1 == total_epochs:
            ckpt_path = (
                config.checkpoint_dir / f"cyclegan_epoch_{epoch + 1:04d}.pt"
            )
            save_checkpoint(
                ckpt_path, epoch, g_ab, g_ba, d_a, d_b,
                opt_g, opt_d_a, opt_d_b, config,
            )
            print(f"  Checkpoint: {ckpt_path}")

        # --- Samples ---
        if (epoch + 1) % config.sample_every == 0:
            generate_and_save_samples(
                g_ab, g_ba, loader_a, loader_b,
                samples_dir, epoch + 1, config.n_samples, device,
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train CycleGAN for chip-type spectrogram translation."
    )
    p.add_argument("--data-dir", type=Path, default=Path("_data/segments"))
    p.add_argument("--checkpoint-dir", type=Path,
                   default=Path("checkpoints/cyclegan"))
    p.add_argument("--resume", type=Path, default=None,
                   help="Path to checkpoint .pt file to resume from")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lambda-cycle", type=float, default=10.0)
    p.add_argument("--lambda-identity", type=float, default=5.0)
    p.add_argument("--decay-epoch", type=int, default=100)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--sample-every", type=int, default=10)
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--chip-a", type=str, default="sid")
    p.add_argument("--chip-b", type=str, default="mod")
    p.add_argument("--device", type=str, default=None,
                   help="PyTorch device (default: mps if available, else cpu)")
    p.add_argument("--num-workers", type=int, default=4)
    return p


def main() -> None:
    """Entry point for CLI invocation."""
    args = _build_parser().parse_args()
    device_str = args.device or (
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    config = CycleGANConfig(
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        decay_epoch=args.decay_epoch,
        lambda_cycle=args.lambda_cycle,
        lambda_identity=args.lambda_identity,
        device=device_str,
        checkpoint_dir=args.checkpoint_dir,
        data_dir=args.data_dir,
        num_workers=args.num_workers,
        save_every=args.save_every,
        sample_every=args.sample_every,
        n_samples=args.n_samples,
        chip_a=args.chip_a,
        chip_b=args.chip_b,
    )
    train(config, resume=args.resume)


if __name__ == "__main__":
    main()

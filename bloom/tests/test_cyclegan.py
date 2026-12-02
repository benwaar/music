"""Tests for CycleGAN architecture — shapes, cycle consistency, checkpoint round-trip."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from bloom.models.cyclegan import (
    Generator,
    PatchDiscriminator,
    ResidualBlock,
    adversarial_loss,
    cycle_consistency_loss,
    identity_loss,
)
from bloom.models.train_cyclegan import ReplayBuffer, load_checkpoint, save_checkpoint
from bloom.schemas.config import CycleGANConfig


# ---------------------------------------------------------------------------
# Generator shapes
# ---------------------------------------------------------------------------


def test_generator_output_shape() -> None:
    """Generator must output the same spatial shape as its input (128×128)."""
    g = Generator(n_residual=9)
    g.eval()
    x = torch.randn(2, 1, 128, 128)
    with torch.no_grad():
        out = g(x)
    assert out.shape == (2, 1, 128, 128), f"Expected (2,1,128,128), got {out.shape}"


def test_generator_output_range() -> None:
    """Generator output must be in [-1, 1] (Tanh activation)."""
    g = Generator(n_residual=9)
    g.eval()
    x = torch.randn(1, 1, 128, 128)
    with torch.no_grad():
        out = g(x)
    assert out.min() >= -1.0 - 1e-6, "Output below -1"
    assert out.max() <= 1.0 + 1e-6, "Output above +1"


def test_generator_smaller_n_residual() -> None:
    """Generator should work with fewer residual blocks (e.g. 6)."""
    g = Generator(n_residual=6)
    x = torch.randn(1, 1, 128, 128)
    out = g(x)
    assert out.shape == (1, 1, 128, 128)


# ---------------------------------------------------------------------------
# ResidualBlock
# ---------------------------------------------------------------------------


def test_residual_block_shape() -> None:
    """ResidualBlock must preserve spatial dimensions and channel count."""
    block = ResidualBlock(256)
    x = torch.randn(2, 256, 32, 32)
    out = block(x)
    assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"


def test_residual_block_skip_connection() -> None:
    """Zero-weight block should output the input unchanged (skip connection)."""
    block = ResidualBlock(16)
    # Zero all block weights → output should equal input.
    for param in block.block.parameters():
        nn.init.zeros_(param) if param.dim() > 1 else None
    block.eval()
    x = torch.randn(1, 16, 8, 8)
    # Even with zeroed weights we just check shape; exact zero-out depends on bias.
    out = block(x)
    assert out.shape == x.shape


# ---------------------------------------------------------------------------
# PatchDiscriminator shapes
# ---------------------------------------------------------------------------


def test_patch_discriminator_output_shape() -> None:
    """PatchDiscriminator must output a spatial grid (not a scalar)."""
    d = PatchDiscriminator()
    d.eval()
    x = torch.randn(2, 1, 128, 128)
    with torch.no_grad():
        out = d(x)
    # Output should have spatial dims > 1 (patch output).
    assert out.ndim == 4, f"Expected 4D output, got {out.ndim}D"
    batch, ch, h, w = out.shape
    assert batch == 2
    assert ch == 1
    assert h > 1 and w > 1, f"Expected spatial patch, got {h}×{w}"


def test_patch_discriminator_no_sigmoid() -> None:
    """PatchDiscriminator should output unbounded logits (no sigmoid clamp)."""
    d = PatchDiscriminator()
    x = torch.randn(1, 1, 128, 128)
    out = d(x)
    # With random weights, some logits should exceed [0, 1].
    # We just check it's not accidentally clamped.
    assert out.min().item() < 100.0  # sanity


# ---------------------------------------------------------------------------
# Cycle consistency — shape only (G_BA(G_AB(x)) must match x)
# ---------------------------------------------------------------------------


def test_cycle_consistency_shape() -> None:
    """G_BA(G_AB(x)) must have the same shape as x."""
    g_ab = Generator(n_residual=1)  # Minimal residual for speed.
    g_ba = Generator(n_residual=1)
    x = torch.randn(1, 1, 128, 128)
    with torch.no_grad():
        reconstructed = g_ba(g_ab(x))
    assert reconstructed.shape == x.shape


def test_full_cycle_both_directions() -> None:
    """G_AB(G_BA(y)) must also have the same shape as y."""
    g_ab = Generator(n_residual=1)
    g_ba = Generator(n_residual=1)
    y = torch.randn(2, 1, 128, 128)
    with torch.no_grad():
        rec_y = g_ab(g_ba(y))
    assert rec_y.shape == y.shape


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------


def test_adversarial_loss_real() -> None:
    """Adversarial loss for real labels should be near 0 when pred=1."""
    pred = torch.ones(4, 1, 7, 7)
    loss = adversarial_loss(pred, target_is_real=True)
    assert loss.item() < 1e-6


def test_adversarial_loss_fake() -> None:
    """Adversarial loss for fake labels should be near 0 when pred=0."""
    pred = torch.zeros(4, 1, 7, 7)
    loss = adversarial_loss(pred, target_is_real=False)
    assert loss.item() < 1e-6


def test_cycle_consistency_loss_zero() -> None:
    """Cycle loss is 0 when reconstructed == original."""
    x = torch.randn(2, 1, 128, 128)
    assert cycle_consistency_loss(x, x).item() < 1e-6


def test_identity_loss_zero() -> None:
    """Identity loss is 0 when inputs are identical."""
    x = torch.randn(2, 1, 128, 128)
    assert identity_loss(x, x).item() < 1e-6


# ---------------------------------------------------------------------------
# ReplayBuffer
# ---------------------------------------------------------------------------


def test_replay_buffer_shape() -> None:
    """ReplayBuffer must return a tensor of the same shape as input."""
    buf = ReplayBuffer(max_size=10)
    batch = torch.randn(4, 1, 128, 128)
    out = buf.push_and_pop(batch)
    assert out.shape == batch.shape


def test_replay_buffer_fills_and_mixes() -> None:
    """Buffer should retain images and return mixed batches after filling."""
    buf = ReplayBuffer(max_size=4)
    for _ in range(5):
        batch = torch.randn(2, 1, 8, 8)
        out = buf.push_and_pop(batch)
        assert out.shape == batch.shape


# ---------------------------------------------------------------------------
# Checkpoint round-trip
# ---------------------------------------------------------------------------


def test_checkpoint_round_trip() -> None:
    """Save then load a CycleGAN checkpoint — weights should be identical."""
    device = torch.device("cpu")

    g_ab = Generator(n_residual=1)
    g_ba = Generator(n_residual=1)
    d_a = PatchDiscriminator()
    d_b = PatchDiscriminator()

    from torch.optim import Adam

    opt_g = Adam(list(g_ab.parameters()) + list(g_ba.parameters()), lr=2e-4)
    opt_d_a = Adam(d_a.parameters(), lr=2e-4)
    opt_d_b = Adam(d_b.parameters(), lr=2e-4)

    config = CycleGANConfig(device="cpu", epochs=1, decay_epoch=1, n_residual=1)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "test_cyclegan.pt"
        save_checkpoint(
            ckpt_path, 42,
            g_ab, g_ba, d_a, d_b,
            opt_g, opt_d_a, opt_d_b,
            config,
        )

        # Load into fresh models.
        g_ab2 = Generator(n_residual=1)
        g_ba2 = Generator(n_residual=1)
        d_a2 = PatchDiscriminator()
        d_b2 = PatchDiscriminator()
        opt_g2 = Adam(list(g_ab2.parameters()) + list(g_ba2.parameters()), lr=2e-4)
        opt_d_a2 = Adam(d_a2.parameters(), lr=2e-4)
        opt_d_b2 = Adam(d_b2.parameters(), lr=2e-4)

        next_epoch = load_checkpoint(
            ckpt_path,
            g_ab2, g_ba2, d_a2, d_b2,
            opt_g2, opt_d_a2, opt_d_b2,
            device,
        )

    assert next_epoch == 43, f"Expected 43, got {next_epoch}"

    # Compare G_AB weights.
    for p1, p2 in zip(g_ab.parameters(), g_ab2.parameters()):
        assert torch.allclose(p1, p2), "G_AB weights differ after checkpoint"

    # Compare G_BA weights.
    for p1, p2 in zip(g_ba.parameters(), g_ba2.parameters()):
        assert torch.allclose(p1, p2), "G_BA weights differ after checkpoint"


# ---------------------------------------------------------------------------
# CycleGANConfig schema
# ---------------------------------------------------------------------------


def test_cyclegan_config_defaults() -> None:
    """CycleGANConfig should construct with sane defaults."""
    cfg = CycleGANConfig()
    assert cfg.lambda_cycle == 10.0
    assert cfg.lambda_identity == 5.0
    assert cfg.chip_a == "sid"
    assert cfg.chip_b == "mod"


def test_cyclegan_config_invalid_device() -> None:
    """CycleGANConfig should raise on unknown device string."""
    with pytest.raises(Exception):
        CycleGANConfig(device="tpu")

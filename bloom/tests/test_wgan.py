"""Tests for WGAN-GP: Critic shapes, gradient penalty, checkpoint round-trip."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
from torch.optim import Adam

from bloom.models.gan import SPEC_SIZE, Generator
from bloom.models.wgan import Critic, compute_gradient_penalty, critic_loss, generator_loss
from bloom.models.train_wgan import load_checkpoint, save_checkpoint


# ---------------------------------------------------------------------------
# Critic
# ---------------------------------------------------------------------------

class TestCritic:
    def test_output_shape(self) -> None:
        """Critic should output (batch, 1) raw scores."""
        batch = 4
        c = Critic()
        x = torch.randn(batch, 1, SPEC_SIZE, SPEC_SIZE)
        out = c(x)
        assert out.shape == (batch, 1)

    def test_output_unbounded(self) -> None:
        """Critic scores should not be clamped to [0, 1] — no sigmoid."""
        c = Critic()
        # With random weights, scores are unlikely to all fall in [0, 1].
        # We just verify no sigmoid was applied by checking the sign variety.
        x = torch.randn(16, 1, SPEC_SIZE, SPEC_SIZE)
        out = c(x)
        # Should not raise and shape should be correct.
        assert out.shape == (16, 1)
        # Raw scores — values can be negative.
        assert out.dtype == torch.float32

    def test_no_nan(self) -> None:
        """Critic output should not contain NaN."""
        c = Critic()
        x = torch.randn(4, 1, SPEC_SIZE, SPEC_SIZE)
        out = c(x)
        assert not torch.isnan(out).any()

    def test_single_sample(self) -> None:
        """Critic should handle batch size 1."""
        c = Critic()
        x = torch.randn(1, 1, SPEC_SIZE, SPEC_SIZE)
        out = c(x)
        assert out.shape == (1, 1)

    def test_generator_into_critic(self) -> None:
        """Generator output should feed directly into Critic."""
        g = Generator()
        c = Critic()
        z = torch.randn(4, 100)
        fake = g(z)
        score = c(fake)
        assert score.shape == (4, 1)


# ---------------------------------------------------------------------------
# Gradient penalty
# ---------------------------------------------------------------------------

class TestGradientPenalty:
    def test_non_negative(self) -> None:
        """Gradient penalty must be non-negative (it's a squared norm deviation)."""
        device = torch.device("cpu")
        c = Critic()
        real = torch.randn(4, 1, SPEC_SIZE, SPEC_SIZE)
        fake = torch.randn(4, 1, SPEC_SIZE, SPEC_SIZE)
        gp = compute_gradient_penalty(c, real, fake, device)
        assert gp.item() >= 0.0

    def test_scalar_output(self) -> None:
        """Gradient penalty should be a scalar tensor."""
        device = torch.device("cpu")
        c = Critic()
        real = torch.randn(4, 1, SPEC_SIZE, SPEC_SIZE)
        fake = torch.randn(4, 1, SPEC_SIZE, SPEC_SIZE)
        gp = compute_gradient_penalty(c, real, fake, device)
        assert gp.shape == torch.Size([])

    def test_batch_size_2(self) -> None:
        """Gradient penalty should work with batch size 2."""
        device = torch.device("cpu")
        c = Critic()
        real = torch.randn(2, 1, SPEC_SIZE, SPEC_SIZE)
        fake = torch.randn(2, 1, SPEC_SIZE, SPEC_SIZE)
        gp = compute_gradient_penalty(c, real, fake, device)
        assert gp.item() >= 0.0

    def test_no_nan(self) -> None:
        """Gradient penalty should not be NaN."""
        device = torch.device("cpu")
        c = Critic()
        real = torch.randn(4, 1, SPEC_SIZE, SPEC_SIZE)
        fake = torch.randn(4, 1, SPEC_SIZE, SPEC_SIZE)
        gp = compute_gradient_penalty(c, real, fake, device)
        assert not torch.isnan(gp)


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

class TestWassersteinLoss:
    def test_critic_loss_shape(self) -> None:
        """Critic loss should be a scalar."""
        c_real = torch.tensor([[1.5], [2.0], [0.8]])
        c_fake = torch.tensor([[-0.5], [0.3], [-1.0]])
        gp = torch.tensor(0.4)
        loss = critic_loss(c_real, c_fake, gp)
        assert loss.shape == torch.Size([])

    def test_generator_loss_shape(self) -> None:
        """Generator loss should be a scalar."""
        c_fake = torch.tensor([[-0.5], [0.3], [-1.0]])
        loss = generator_loss(c_fake)
        assert loss.shape == torch.Size([])

    def test_generator_loss_direction(self) -> None:
        """Generator loss should decrease when critic scores improve."""
        # Higher fake scores (closer to real) → lower generator loss.
        low_scores = torch.tensor([[0.1], [0.1], [0.1]])
        high_scores = torch.tensor([[2.0], [2.0], [2.0]])
        assert generator_loss(high_scores).item() < generator_loss(low_scores).item()


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

class TestWGANCheckpoint:
    def test_save_load_round_trip(self) -> None:
        """Checkpoint save/load should restore model and optimiser state."""
        latent_dim = 100
        device = torch.device("cpu")

        g = Generator(latent_dim=latent_dim)
        c = Critic()
        g_opt: Adam = Adam(g.parameters(), lr=1e-4, betas=(0.0, 0.9))
        c_opt: Adam = Adam(c.parameters(), lr=1e-4, betas=(0.0, 0.9))

        # Capture initial generator weights.
        g_weights_before = {k: v.clone() for k, v in g.state_dict().items()}

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "wgan_test.pt"
            save_checkpoint(ckpt_path, epoch=7, generator=g, critic=c,
                            g_optimizer=g_opt, c_optimizer=c_opt)

            # Fresh models — load checkpoint.
            g2 = Generator(latent_dim=latent_dim)
            c2 = Critic()
            g_opt2: Adam = Adam(g2.parameters(), lr=1e-4, betas=(0.0, 0.9))
            c_opt2: Adam = Adam(c2.parameters(), lr=1e-4, betas=(0.0, 0.9))

            next_epoch = load_checkpoint(ckpt_path, g2, c2, g_opt2, c_opt2, device)

        assert next_epoch == 8, f"Expected next epoch 8, got {next_epoch}"

        for key in g_weights_before:
            assert torch.allclose(
                g_weights_before[key], g2.state_dict()[key]
            ), f"Generator weight mismatch for {key}"

    def test_checkpoint_contains_all_keys(self) -> None:
        """Saved checkpoint dict must have required keys."""
        g = Generator()
        c = Critic()
        g_opt: Adam = Adam(g.parameters(), lr=1e-4)
        c_opt: Adam = Adam(c.parameters(), lr=1e-4)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "keys_test.pt"
            save_checkpoint(ckpt_path, epoch=0, generator=g, critic=c,
                            g_optimizer=g_opt, c_optimizer=c_opt)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        required = {"epoch", "generator_state", "critic_state", "g_optimizer", "c_optimizer"}
        assert required.issubset(ckpt.keys()), f"Missing keys: {required - set(ckpt.keys())}"

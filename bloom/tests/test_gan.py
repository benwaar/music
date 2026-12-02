"""Tests for vanilla GAN: shapes, checkpoint round-trip, config validation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
from torch.optim import Adam

from bloom.models.gan import SPEC_SIZE, Discriminator, Generator
from bloom.models.train_gan import load_checkpoint, save_checkpoint
from bloom.schemas.config import GANConfig


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class TestGenerator:
    def test_output_shape(self) -> None:
        """Generator should output (batch, 1, SPEC_SIZE, SPEC_SIZE)."""
        latent_dim = 100
        batch = 4
        g = Generator(latent_dim=latent_dim)
        z = torch.randn(batch, latent_dim)
        out = g(z)
        assert out.shape == (batch, 1, SPEC_SIZE, SPEC_SIZE)

    def test_output_range(self) -> None:
        """Generator output should be in [-1, 1] (Tanh)."""
        g = Generator(latent_dim=100)
        z = torch.randn(8, 100)
        out = g(z)
        assert out.min().item() >= -1.0 - 1e-5
        assert out.max().item() <= 1.0 + 1e-5

    def test_custom_latent_dim(self) -> None:
        """Generator should accept any positive latent_dim."""
        g = Generator(latent_dim=64)
        z = torch.randn(2, 64)
        out = g(z)
        assert out.shape == (2, 1, SPEC_SIZE, SPEC_SIZE)

    def test_no_nan(self) -> None:
        """Generator output should not contain NaN."""
        g = Generator()
        z = torch.randn(4, 100)
        out = g(z)
        assert not torch.isnan(out).any()


# ---------------------------------------------------------------------------
# Discriminator
# ---------------------------------------------------------------------------

class TestDiscriminator:
    def test_output_shape(self) -> None:
        """Discriminator should output (batch, 1) probabilities."""
        batch = 4
        d = Discriminator()
        x = torch.randn(batch, 1, SPEC_SIZE, SPEC_SIZE)
        out = d(x)
        assert out.shape == (batch, 1)

    def test_output_range(self) -> None:
        """Discriminator output should be in [0, 1] (Sigmoid)."""
        d = Discriminator()
        x = torch.randn(8, 1, SPEC_SIZE, SPEC_SIZE)
        out = d(x)
        assert out.min().item() >= 0.0 - 1e-5
        assert out.max().item() <= 1.0 + 1e-5

    def test_no_nan(self) -> None:
        """Discriminator output should not contain NaN."""
        d = Discriminator()
        x = torch.randn(4, 1, SPEC_SIZE, SPEC_SIZE)
        out = d(x)
        assert not torch.isnan(out).any()

    def test_single_sample(self) -> None:
        """Discriminator should handle batch size 1."""
        d = Discriminator()
        x = torch.randn(1, 1, SPEC_SIZE, SPEC_SIZE)
        out = d(x)
        assert out.shape == (1, 1)


# ---------------------------------------------------------------------------
# GAN round-trip
# ---------------------------------------------------------------------------

class TestGANRoundTrip:
    def test_generator_into_discriminator(self) -> None:
        """Generator output should feed directly into Discriminator."""
        g = Generator()
        d = Discriminator()
        z = torch.randn(4, 100)
        fake = g(z)
        prob = d(fake)
        assert prob.shape == (4, 1)


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

class TestCheckpoint:
    def test_save_load_round_trip(self) -> None:
        """Checkpoint save/load should restore model and optimiser state."""
        latent_dim = 100
        device = torch.device("cpu")

        g = Generator(latent_dim=latent_dim)
        d = Discriminator()
        g_opt: Adam = Adam(g.parameters(), lr=2e-4)
        d_opt: Adam = Adam(d.parameters(), lr=2e-4)

        # Capture initial weights.
        g_weights_before = {k: v.clone() for k, v in g.state_dict().items()}

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "test_checkpoint.pt"
            save_checkpoint(ckpt_path, epoch=5, generator=g, discriminator=d,
                            g_optimizer=g_opt, d_optimizer=d_opt)

            # Create fresh models and load.
            g2 = Generator(latent_dim=latent_dim)
            d2 = Discriminator()
            g_opt2: Adam = Adam(g2.parameters(), lr=2e-4)
            d_opt2: Adam = Adam(d2.parameters(), lr=2e-4)

            next_epoch = load_checkpoint(ckpt_path, g2, d2, g_opt2, d_opt2, device)

        assert next_epoch == 6, f"Expected next epoch 6, got {next_epoch}"

        # Weights should match.
        for key in g_weights_before:
            assert torch.allclose(
                g_weights_before[key], g2.state_dict()[key]
            ), f"Generator weight mismatch for {key}"

    def test_checkpoint_contains_all_keys(self) -> None:
        """Saved checkpoint dict must have required keys."""
        g = Generator()
        d = Discriminator()
        g_opt: Adam = Adam(g.parameters(), lr=2e-4)
        d_opt: Adam = Adam(d.parameters(), lr=2e-4)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "keys_test.pt"
            save_checkpoint(ckpt_path, epoch=0, generator=g, discriminator=d,
                            g_optimizer=g_opt, d_optimizer=d_opt)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        required = {"epoch", "generator_state", "discriminator_state", "g_optimizer", "d_optimizer"}
        assert required.issubset(ckpt.keys()), f"Missing keys: {required - set(ckpt.keys())}"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestGANConfig:
    def test_defaults(self) -> None:
        """Config should initialise with sensible defaults."""
        cfg = GANConfig()
        assert cfg.lr == pytest.approx(2e-4)
        assert cfg.batch_size == 32
        assert cfg.latent_dim == 100
        assert cfg.epochs == 50

    def test_custom_values(self) -> None:
        """Config should accept custom values."""
        cfg = GANConfig(lr=1e-3, batch_size=64, latent_dim=200, epochs=100)
        assert cfg.batch_size == 64
        assert cfg.latent_dim == 200

    def test_valid_devices(self) -> None:
        """Config should accept cpu, mps, cuda."""
        for dev in ("cpu", "mps", "cuda"):
            cfg = GANConfig(device=dev)
            assert cfg.device == dev

    def test_invalid_device(self) -> None:
        """Config should reject unknown device strings."""
        with pytest.raises(Exception):
            GANConfig(device="tpu")

    def test_path_coercion(self) -> None:
        """Config should coerce string paths to Path objects."""
        cfg = GANConfig(checkpoint_dir="my/checkpoints")  # type: ignore[arg-type]
        assert isinstance(cfg.checkpoint_dir, Path)

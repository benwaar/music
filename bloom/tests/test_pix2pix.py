"""Tests for pix2pix U-Net generator and PatchGAN discriminator.

Tests:
- U-Net generator: input → output same shape (1, 128, 128)
- U-Net skip connections: encoder feature maps have expected spatial sizes
- PatchGAN discriminator: output is (batch, 1, 14, 14) patch logits
- Checkpoint round-trip: save then load preserves weights exactly
- Training step: losses are finite scalars, gradients flow
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from bloom.models.gan import SPEC_SIZE
from bloom.models.pix2pix import PATCH_SIZE, PatchGANDiscriminator, UNetGenerator
from bloom.models.train_pix2pix import (
    Pix2PixTrainState,
    load_checkpoint,
    save_checkpoint,
)
from bloom.schemas.config import Pix2PixConfig


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def device() -> torch.device:
    return torch.device("cpu")


@pytest.fixture()
def generator(device: torch.device) -> UNetGenerator:
    return UNetGenerator().to(device)


@pytest.fixture()
def discriminator(device: torch.device) -> PatchGANDiscriminator:
    return PatchGANDiscriminator().to(device)


def _random_spec(batch: int = 2, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Random spectrogram batch, shape (batch, 1, 128, 128)."""
    return torch.randn(batch, 1, SPEC_SIZE, SPEC_SIZE, device=device)


# ---------------------------------------------------------------------------
# Generator shape tests
# ---------------------------------------------------------------------------


class TestUNetGenerator:
    def test_output_same_shape_as_input(self, generator: UNetGenerator) -> None:
        """Generator must output the same spatial shape it receives."""
        x = _random_spec(batch=2)
        out = generator(x)
        assert out.shape == x.shape, (
            f"Expected output shape {x.shape}, got {out.shape}"
        )

    def test_output_values_in_range(self, generator: UNetGenerator) -> None:
        """Tanh output must stay in [-1, 1]."""
        x = _random_spec(batch=2)
        out = generator(x)
        assert out.min() >= -1.0 - 1e-6
        assert out.max() <= 1.0 + 1e-6

    def test_batch_size_one(self, generator: UNetGenerator) -> None:
        """Must handle batch size 1 (pix2pix paper default)."""
        x = _random_spec(batch=1)
        out = generator(x)
        assert out.shape == (1, 1, SPEC_SIZE, SPEC_SIZE)

    def test_encoder_feature_map_sizes(self, generator: UNetGenerator) -> None:
        """Skip-connection feature maps must have correct spatial sizes."""
        x = _random_spec(batch=1)

        e1 = generator.e1(x)
        e2 = generator.e2(e1)
        e3 = generator.e3(e2)
        e4 = generator.e4(e3)
        e5 = generator.e5(e4)
        e6 = generator.e6(e5)
        e7 = generator.e7(e6)

        assert e1.shape[2:] == (64, 64),  f"E1 spatial: {e1.shape[2:]}"
        assert e2.shape[2:] == (32, 32),  f"E2 spatial: {e2.shape[2:]}"
        assert e3.shape[2:] == (16, 16),  f"E3 spatial: {e3.shape[2:]}"
        assert e4.shape[2:] == (8, 8),    f"E4 spatial: {e4.shape[2:]}"
        assert e5.shape[2:] == (4, 4),    f"E5 spatial: {e5.shape[2:]}"
        assert e6.shape[2:] == (2, 2),    f"E6 spatial: {e6.shape[2:]}"
        assert e7.shape[2:] == (1, 1),    f"E7 spatial: {e7.shape[2:]}"  # bottleneck

    def test_skip_connections_preserve_channels(self, generator: UNetGenerator) -> None:
        """Encoder levels must produce the expected channel counts."""
        x = _random_spec(batch=1)

        e1 = generator.e1(x)
        e2 = generator.e2(e1)
        e3 = generator.e3(e2)
        e4 = generator.e4(e3)
        e5 = generator.e5(e4)
        e6 = generator.e6(e5)
        e7 = generator.e7(e6)

        assert e1.shape[1] == 64,  f"E1 channels: {e1.shape[1]}"
        assert e2.shape[1] == 128, f"E2 channels: {e2.shape[1]}"
        assert e3.shape[1] == 256, f"E3 channels: {e3.shape[1]}"
        assert e4.shape[1] == 512, f"E4 channels: {e4.shape[1]}"
        assert e5.shape[1] == 512, f"E5 channels: {e5.shape[1]}"
        assert e6.shape[1] == 512, f"E6 channels: {e6.shape[1]}"
        assert e7.shape[1] == 512, f"E7 channels (bottleneck): {e7.shape[1]}"


# ---------------------------------------------------------------------------
# Discriminator shape tests
# ---------------------------------------------------------------------------


class TestPatchGANDiscriminator:
    def test_output_is_patch_logits(self, discriminator: PatchGANDiscriminator) -> None:
        """Discriminator must output (batch, 1, PATCH_SIZE, PATCH_SIZE) logits."""
        source = _random_spec(batch=2)
        target = _random_spec(batch=2)
        out = discriminator(source, target)
        assert out.shape == (2, 1, PATCH_SIZE, PATCH_SIZE), (
            f"Expected (2, 1, {PATCH_SIZE}, {PATCH_SIZE}), got {out.shape}"
        )

    def test_no_sigmoid_on_output(self, discriminator: PatchGANDiscriminator) -> None:
        """Output should be raw logits (not in [0, 1] after sigmoid)."""
        source = _random_spec(batch=2)
        target = _random_spec(batch=2)
        out = discriminator(source, target)
        # Raw logits can range well beyond [0,1] — verify at least some are outside
        # for a randomly-initialised discriminator on random noise.
        assert (out.abs() > 0.5).any(), "Expected raw logits with magnitude > 0.5"

    def test_concatenates_source_and_target(
        self, discriminator: PatchGANDiscriminator
    ) -> None:
        """Discriminator output must differ when target changes (conditioned on input)."""
        source = _random_spec(batch=1)
        target_a = _random_spec(batch=1)
        target_b = _random_spec(batch=1)
        out_a = discriminator(source, target_a)
        out_b = discriminator(source, target_b)
        # Should differ because target_a != target_b
        assert not torch.allclose(out_a, out_b)


# ---------------------------------------------------------------------------
# Loss + gradient flow
# ---------------------------------------------------------------------------


class TestTrainingStep:
    def test_discriminator_loss_finite(
        self,
        generator: UNetGenerator,
        discriminator: PatchGANDiscriminator,
        device: torch.device,
    ) -> None:
        """Discriminator loss should be a finite scalar."""
        bce = nn.BCEWithLogitsLoss()
        source = _random_spec(batch=2, device=device)
        target_real = _random_spec(batch=2, device=device)

        fake = generator(source).detach()
        real_labels = torch.ones(2, 1, PATCH_SIZE, PATCH_SIZE, device=device)
        fake_labels = torch.zeros(2, 1, PATCH_SIZE, PATCH_SIZE, device=device)

        d_real = discriminator(source, target_real)
        d_fake = discriminator(source, fake)
        d_loss = (bce(d_real, real_labels) + bce(d_fake, fake_labels)) * 0.5

        assert d_loss.isfinite(), f"D loss not finite: {d_loss.item()}"

    def test_generator_loss_finite(
        self,
        generator: UNetGenerator,
        discriminator: PatchGANDiscriminator,
        device: torch.device,
    ) -> None:
        """Generator loss (adv + L1) should be a finite scalar."""
        bce = nn.BCEWithLogitsLoss()
        l1 = nn.L1Loss()
        lambda_l1 = 100.0

        source = _random_spec(batch=2, device=device)
        target_real = _random_spec(batch=2, device=device)

        fake = generator(source)
        real_labels = torch.ones(2, 1, PATCH_SIZE, PATCH_SIZE, device=device)

        d_fake = discriminator(source, fake)
        g_loss = bce(d_fake, real_labels) + l1(fake, target_real) * lambda_l1

        assert g_loss.isfinite(), f"G loss not finite: {g_loss.item()}"

    def test_generator_gradients_flow(
        self,
        generator: UNetGenerator,
        discriminator: PatchGANDiscriminator,
        device: torch.device,
    ) -> None:
        """Generator parameters must receive gradients after backward."""
        bce = nn.BCEWithLogitsLoss()
        l1 = nn.L1Loss()

        source = _random_spec(batch=1, device=device)
        target_real = _random_spec(batch=1, device=device)

        fake = generator(source)
        real_labels = torch.ones(1, 1, PATCH_SIZE, PATCH_SIZE, device=device)
        d_fake = discriminator(source, fake)
        g_loss = bce(d_fake, real_labels) + l1(fake, target_real) * 100.0

        g_opt = torch.optim.Adam(generator.parameters(), lr=1e-4)
        g_opt.zero_grad()
        g_loss.backward()  # type: ignore[no-untyped-call]

        has_grad = any(
            p.grad is not None and p.grad.abs().max() > 0
            for p in generator.parameters()
        )
        assert has_grad, "No generator parameters received gradients"


# ---------------------------------------------------------------------------
# Checkpoint round-trip
# ---------------------------------------------------------------------------


class TestCheckpointRoundTrip:
    def test_save_and_load_preserves_weights(
        self,
        generator: UNetGenerator,
        discriminator: PatchGANDiscriminator,
        device: torch.device,
    ) -> None:
        """Loading a checkpoint must restore all weights exactly."""
        g_opt = torch.optim.Adam(generator.parameters(), lr=2e-4)
        d_opt = torch.optim.Adam(discriminator.parameters(), lr=2e-4)

        # Capture original weights before save.
        original_g_weights = {k: v.clone() for k, v in generator.state_dict().items()}
        original_d_weights = {k: v.clone() for k, v in discriminator.state_dict().items()}

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "pix2pix_test.pt"
            save_checkpoint(ckpt_path, epoch=5, generator=generator,
                            discriminator=discriminator,
                            g_optimizer=g_opt, d_optimizer=d_opt)

            # Reinitialise models (scramble weights).
            gen2 = UNetGenerator().to(device)
            disc2 = PatchGANDiscriminator().to(device)
            g_opt2 = torch.optim.Adam(gen2.parameters(), lr=2e-4)
            d_opt2 = torch.optim.Adam(disc2.parameters(), lr=2e-4)

            next_epoch = load_checkpoint(ckpt_path, gen2, disc2, g_opt2, d_opt2, device)

        assert next_epoch == 6, f"Expected next epoch 6, got {next_epoch}"

        for k, v in gen2.state_dict().items():
            assert torch.allclose(v, original_g_weights[k]), (
                f"Generator weight mismatch at key: {k}"
            )
        for k, v in disc2.state_dict().items():
            assert torch.allclose(v, original_d_weights[k]), (
                f"Discriminator weight mismatch at key: {k}"
            )

    def test_checkpoint_contains_expected_keys(
        self,
        generator: UNetGenerator,
        discriminator: PatchGANDiscriminator,
        device: torch.device,
    ) -> None:
        """Checkpoint dict must contain the standard keys."""
        g_opt = torch.optim.Adam(generator.parameters(), lr=2e-4)
        d_opt = torch.optim.Adam(discriminator.parameters(), lr=2e-4)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "pix2pix_test.pt"
            save_checkpoint(ckpt_path, epoch=0, generator=generator,
                            discriminator=discriminator,
                            g_optimizer=g_opt, d_optimizer=d_opt)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        expected_keys = {
            "epoch", "generator_state", "discriminator_state",
            "g_optimizer", "d_optimizer",
        }
        assert set(ckpt.keys()) == expected_keys


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


class TestPix2PixConfig:
    def test_default_config_is_valid(self) -> None:
        cfg = Pix2PixConfig()
        assert cfg.lambda_l1 == 100.0
        assert cfg.batch_size == 1
        assert cfg.source_chip == "sid"
        assert cfg.target_chip == "mod"

    def test_device_validation_rejects_invalid(self) -> None:
        with pytest.raises(Exception):
            Pix2PixConfig(device="tpu")

    def test_device_mps_accepted(self) -> None:
        cfg = Pix2PixConfig(device="mps")
        assert cfg.device == "mps"

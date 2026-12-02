"""Tests for CrossModalHead and derive_visual_targets."""

import torch
import torch.nn.functional as F
import pytest

from prism.models.cross_modal import (
    CrossModalHead,
    derive_visual_targets,
    visual_params_to_tensor,
)
from prism.schemas.melody import Analysis, Melody, Note
from prism.schemas.visual import CrossModalConfig, VisualParams


BATCH = 4
CONFIG = CrossModalConfig()  # latent_dim=32, visual_dim=5, hidden_dims=[64, 32]


def _make_latent(batch: int = BATCH) -> torch.Tensor:
    torch.manual_seed(42)
    return torch.randn(batch, CONFIG.latent_dim)


def _make_model() -> CrossModalHead:
    return CrossModalHead(CONFIG)


# --- Bright warm melody fixture ---

def _bright_melody() -> Melody:
    return Melody(
        title="Bright Test",
        tempo=120,
        analysis=Analysis(
            mood="bright, cheerful",
            energy="high",
            movement="ascending",
            character="playful",
            rhythm="bouncy",
        ),
        notes=[Note(note="G5", beats=1.0), Note(note="B5", beats=1.0)],
    )


# --- Dark cool melody fixture ---

def _dark_melody() -> Melody:
    return Melody(
        title="Dark Test",
        tempo=70,
        analysis=Analysis(
            mood="dark, mysterious",
            energy="calm and restrained",
            movement="arching",
            character="elegant",
            rhythm="legato",
        ),
        notes=[Note(note="Ab3", beats=1.0), Note(note="F#3", beats=1.0)],
    )


# --- Forward pass shape tests ---

def test_forward_output_shape() -> None:
    model = _make_model()
    z = _make_latent()
    out = model(z)
    assert out.shape == (BATCH, CONFIG.visual_dim)


def test_forward_single_sample_shape() -> None:
    model = _make_model()
    z = _make_latent(batch=1)
    out = model(z)
    assert out.shape == (1, CONFIG.visual_dim)


# --- Output range tests ---

def test_hue_in_range() -> None:
    model = _make_model()
    z = _make_latent()
    out = model(z)
    hue = out[:, 0]
    assert (hue >= 0.0).all(), f"hue min = {hue.min():.4f}"
    assert (hue <= 360.0).all(), f"hue max = {hue.max():.4f}"


def test_saturation_in_range() -> None:
    model = _make_model()
    z = _make_latent()
    out = model(z)
    sat = out[:, 1]
    assert (sat >= 0.0).all()
    assert (sat <= 1.0).all()


def test_brightness_in_range() -> None:
    model = _make_model()
    z = _make_latent()
    out = model(z)
    bri = out[:, 2]
    assert (bri >= 0.0).all()
    assert (bri <= 1.0).all()


def test_motion_in_range() -> None:
    model = _make_model()
    z = _make_latent()
    out = model(z)
    mot = out[:, 3]
    assert (mot >= 0.0).all()
    assert (mot <= 1.0).all()


def test_texture_in_range() -> None:
    model = _make_model()
    z = _make_latent()
    out = model(z)
    tex = out[:, 4]
    assert (tex >= 0.0).all()
    assert (tex <= 1.0).all()


def test_all_outputs_in_range_random_inputs() -> None:
    """Stress test: many random inputs should all stay within valid ranges."""
    torch.manual_seed(0)
    model = _make_model()
    z = torch.randn(100, CONFIG.latent_dim)
    out = model(z)
    assert (out[:, 0] >= 0.0).all() and (out[:, 0] <= 360.0).all()
    assert (out[:, 1:] >= 0.0).all() and (out[:, 1:] <= 1.0).all()


# --- Custom config test ---

def test_custom_hidden_dims() -> None:
    cfg = CrossModalConfig(hidden_dims=[128, 64, 32])
    model = CrossModalHead(cfg)
    z = torch.randn(2, cfg.latent_dim)
    out = model(z)
    assert out.shape == (2, cfg.visual_dim)


# --- Proxy target derivation tests ---

def test_derive_targets_returns_list_of_visual_params() -> None:
    melodies = [_bright_melody(), _dark_melody()]
    targets = derive_visual_targets(melodies)
    assert len(targets) == 2
    assert all(isinstance(t, VisualParams) for t in targets)


def test_bright_melody_warm_hue() -> None:
    """Bright/cheerful mood should produce warm hue (< 120°)."""
    targets = derive_visual_targets([_bright_melody()])
    assert targets[0].hue < 120.0, f"expected warm hue, got {targets[0].hue}"


def test_dark_melody_cool_hue() -> None:
    """Dark/mysterious mood should produce cool hue (> 120°)."""
    targets = derive_visual_targets([_dark_melody()])
    assert targets[0].hue > 120.0, f"expected cool hue, got {targets[0].hue}"


def test_high_energy_high_saturation() -> None:
    targets = derive_visual_targets([_bright_melody()])
    assert targets[0].saturation >= 0.7, f"expected high saturation, got {targets[0].saturation}"


def test_low_energy_low_saturation() -> None:
    targets = derive_visual_targets([_dark_melody()])
    assert targets[0].saturation <= 0.5, f"expected low saturation, got {targets[0].saturation}"


def test_bright_melody_higher_brightness() -> None:
    """High register notes (G5, B5) → higher brightness than low register (Ab3, F#3)."""
    bright = derive_visual_targets([_bright_melody()])[0]
    dark = derive_visual_targets([_dark_melody()])[0]
    assert bright.brightness > dark.brightness


def test_bouncy_rhythm_high_texture() -> None:
    """Bouncy rhythm → higher texture than legato."""
    bright = derive_visual_targets([_bright_melody()])[0]  # bouncy
    dark = derive_visual_targets([_dark_melody()])[0]      # legato
    assert bright.texture > dark.texture


def test_target_pydantic_validation_passes() -> None:
    """All derived targets should pass VisualParams Pydantic validation."""
    melodies = [_bright_melody(), _dark_melody()]
    targets = derive_visual_targets(melodies)
    for t in targets:
        # Re-validate by round-tripping through model
        VisualParams(**t.model_dump())


def test_derive_targets_empty_list() -> None:
    assert derive_visual_targets([]) == []


def test_derive_targets_minimal_analysis() -> None:
    """Melody with only one analysis field should not raise."""
    melody = Melody(
        title="Minimal",
        tempo=100,
        analysis=Analysis(mood="peaceful"),
        notes=[Note(note="C4", beats=1.0), Note(note="D4", beats=1.0)],
    )
    targets = derive_visual_targets([melody])
    assert len(targets) == 1


# --- visual_params_to_tensor tests ---

def test_params_to_tensor_shape() -> None:
    params = [
        VisualParams(hue=45.0, saturation=0.8, brightness=0.7, motion=0.6, texture=0.3),
        VisualParams(hue=230.0, saturation=0.3, brightness=0.4, motion=0.3, texture=0.2),
    ]
    t = visual_params_to_tensor(params)
    assert t.shape == (2, 5)


def test_params_to_tensor_values() -> None:
    p = VisualParams(hue=90.0, saturation=0.5, brightness=0.6, motion=0.4, texture=0.7)
    t = visual_params_to_tensor([p])
    assert t[0, 0].item() == pytest.approx(90.0)
    assert t[0, 1].item() == pytest.approx(0.5)


# --- Loss computation tests ---

def test_mse_loss_computes() -> None:
    model = _make_model()
    z = _make_latent()
    predicted = model(z)
    targets = torch.rand(BATCH, CONFIG.visual_dim)
    # Scale targets: hue column to [0, 360], rest already [0, 1]
    targets[:, 0] = targets[:, 0] * 360.0
    loss = F.mse_loss(predicted, targets)
    assert loss.item() >= 0.0
    assert not torch.isnan(loss)


def test_loss_zero_when_outputs_match() -> None:
    model = _make_model()
    z = _make_latent(batch=1)
    out = model(z)
    loss = F.mse_loss(out, out.detach())
    assert loss.item() == pytest.approx(0.0)


def test_loss_decreases_over_steps() -> None:
    """MSE loss should decrease when training on a fixed target."""
    torch.manual_seed(7)
    model = _make_model()
    z = _make_latent(batch=8)
    target = torch.rand(8, CONFIG.visual_dim)
    target[:, 0] = target[:, 0] * 360.0
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)

    losses: list[float] = []
    for _ in range(20):
        optimiser.zero_grad()
        pred = model(z)
        loss = F.mse_loss(pred, target)
        loss.backward()
        optimiser.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0], (
        f"Loss did not decrease: {losses[0]:.4f} → {losses[-1]:.4f}"
    )

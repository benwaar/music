import pytest
from pydantic import ValidationError

from prism.schemas.visual import CrossModalConfig, VisualParams


# --- VisualParams ---


def test_visual_params_valid() -> None:
    vp = VisualParams(hue=180.0, saturation=0.5, brightness=0.8, motion=0.3, texture=0.6)
    assert vp.hue == 180.0
    assert vp.saturation == 0.5
    assert vp.brightness == 0.8
    assert vp.motion == 0.3
    assert vp.texture == 0.6


def test_visual_params_boundary_min() -> None:
    vp = VisualParams(hue=0.0, saturation=0.0, brightness=0.0, motion=0.0, texture=0.0)
    assert vp.hue == 0.0


def test_visual_params_boundary_max() -> None:
    vp = VisualParams(hue=360.0, saturation=1.0, brightness=1.0, motion=1.0, texture=1.0)
    assert vp.hue == 360.0


def test_visual_params_hue_too_high() -> None:
    with pytest.raises(ValidationError):
        VisualParams(hue=361.0, saturation=0.5, brightness=0.5, motion=0.5, texture=0.5)


def test_visual_params_hue_negative() -> None:
    with pytest.raises(ValidationError):
        VisualParams(hue=-1.0, saturation=0.5, brightness=0.5, motion=0.5, texture=0.5)


def test_visual_params_saturation_too_high() -> None:
    with pytest.raises(ValidationError):
        VisualParams(hue=90.0, saturation=1.1, brightness=0.5, motion=0.5, texture=0.5)


def test_visual_params_brightness_negative() -> None:
    with pytest.raises(ValidationError):
        VisualParams(hue=90.0, saturation=0.5, brightness=-0.1, motion=0.5, texture=0.5)


def test_visual_params_motion_too_high() -> None:
    with pytest.raises(ValidationError):
        VisualParams(hue=90.0, saturation=0.5, brightness=0.5, motion=1.5, texture=0.5)


def test_visual_params_texture_negative() -> None:
    with pytest.raises(ValidationError):
        VisualParams(hue=90.0, saturation=0.5, brightness=0.5, motion=0.5, texture=-0.01)


# --- CrossModalConfig ---


def test_cross_modal_config_defaults() -> None:
    cfg = CrossModalConfig()
    assert cfg.hidden_dims == [64, 32]
    assert cfg.learning_rate == pytest.approx(1e-3)
    assert cfg.epochs == 100
    assert cfg.latent_dim == 32
    assert cfg.visual_dim == 5


def test_cross_modal_config_custom() -> None:
    cfg = CrossModalConfig(hidden_dims=[128, 64, 32], learning_rate=5e-4, epochs=200, latent_dim=64, visual_dim=5)
    assert cfg.hidden_dims == [128, 64, 32]
    assert cfg.latent_dim == 64


def test_cross_modal_config_invalid_lr() -> None:
    with pytest.raises(ValidationError):
        CrossModalConfig(learning_rate=0.0)


def test_cross_modal_config_invalid_epochs() -> None:
    with pytest.raises(ValidationError):
        CrossModalConfig(epochs=0)


def test_cross_modal_config_invalid_latent_dim() -> None:
    with pytest.raises(ValidationError):
        CrossModalConfig(latent_dim=0)


def test_cross_modal_config_invalid_visual_dim() -> None:
    with pytest.raises(ValidationError):
        CrossModalConfig(visual_dim=-1)

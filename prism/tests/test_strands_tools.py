"""Tests for prism.strands.tools — Strands-compatible tool wrappers."""

from pathlib import Path

import pytest

from prism.strands.tools import (
    cross_modal_map,
    evaluate_model,
    load_corpus,
    suggest_next_experiment,
    train_model,
)

_FIXTURES = Path(__file__).parent / "fixtures"
_MISSING = Path(__file__).parent / "_nonexistent_dir_xyz"


# ---------------------------------------------------------------------------
# load_corpus
# ---------------------------------------------------------------------------


def test_load_corpus() -> None:
    result = load_corpus(str(_FIXTURES))
    assert "count" in result
    assert result["count"] > 0
    assert "data_dir" in result
    assert "error" not in result


def test_load_corpus_missing_dir() -> None:
    result = load_corpus(str(_MISSING))
    assert "error" in result
    assert "not found" in result["error"].lower() or "nonexistent" in result["error"].lower()


def test_load_corpus_empty_dir(tmp_path: Path) -> None:
    result = load_corpus(str(tmp_path))
    assert "error" in result


# ---------------------------------------------------------------------------
# train_model
# ---------------------------------------------------------------------------


def test_train_model() -> None:
    result = train_model(
        latent_dim=8,
        hidden_dim=32,
        lr=1e-2,
        epochs=2,
        batch_size=4,
        kl_weight=0.5,
        data_dir=str(_FIXTURES),
    )
    assert "error" not in result, result.get("error")
    assert "best_epoch" in result
    assert "best_loss" in result
    assert "metrics_summary" in result
    assert "config" in result
    assert isinstance(result["metrics_summary"], list)
    assert len(result["metrics_summary"]) == 2  # 2 epochs
    assert result["config"]["latent_dim"] == 8
    assert result["config"]["epochs"] == 2


def test_train_model_bad_dir() -> None:
    result = train_model(
        latent_dim=8,
        hidden_dim=32,
        lr=1e-2,
        epochs=2,
        batch_size=4,
        kl_weight=1.0,
        data_dir=str(_MISSING),
    )
    assert "error" in result


# ---------------------------------------------------------------------------
# evaluate_model
# ---------------------------------------------------------------------------


def test_evaluate_model() -> None:
    result = evaluate_model(
        best_epoch=3,
        best_loss=0.4,
        recon_loss=0.3,
        kl_loss=0.1,
    )
    assert "summary" in result
    assert "best_epoch" in result
    assert result["best_epoch"] == 3
    assert "quality" in result
    assert isinstance(result["summary"], str)
    assert "epoch 3" in result["summary"]


def test_evaluate_model_quality_labels() -> None:
    assert evaluate_model(0, 0.05, 0.04, 0.01)["quality"] == "excellent"
    assert evaluate_model(0, 0.3, 0.25, 0.05)["quality"] == "good"
    assert evaluate_model(0, 0.8, 0.7, 0.1)["quality"] == "moderate"
    assert evaluate_model(0, 1.5, 1.2, 0.3)["quality"] == "needs improvement"


# ---------------------------------------------------------------------------
# cross_modal_map
# ---------------------------------------------------------------------------


def test_cross_modal_map() -> None:
    result = cross_modal_map(
        hue=0.6,
        saturation=0.8,
        brightness=0.9,
        motion=0.7,
        texture=0.2,
    )
    assert "description" in result
    assert isinstance(result["description"], str)
    assert len(result["description"]) > 0
    # check round-trip of numeric fields
    assert result["hue"] == pytest.approx(0.6)
    assert result["saturation"] == pytest.approx(0.8)


def test_cross_modal_map_warm() -> None:
    result = cross_modal_map(hue=0.05, saturation=0.9, brightness=0.8, motion=0.8, texture=0.8)
    assert "warm" in result["description"]


def test_cross_modal_map_cool() -> None:
    result = cross_modal_map(hue=0.6, saturation=0.3, brightness=0.3, motion=0.2, texture=0.1)
    assert "cool" in result["description"]


# ---------------------------------------------------------------------------
# suggest_next_experiment
# ---------------------------------------------------------------------------


def test_suggest_next_experiment_empty(tmp_path: Path) -> None:
    result = suggest_next_experiment(str(tmp_path))
    assert "experiments" in result
    assert result["experiments"] == []
    assert "suggestion_context" in result
    assert "no experiments" in result["suggestion_context"].lower()


def test_suggest_next_experiment_missing_dir(tmp_path: Path) -> None:
    missing = tmp_path / "nope"
    result = suggest_next_experiment(str(missing))
    # missing dir → list_experiments returns [] → same no-experiments path
    assert "experiments" in result
    assert result["experiments"] == []

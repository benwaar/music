"""Tests for prism.agents — tools, fallback extraction, and agent integration."""

import asyncio
import os
from datetime import datetime
from pathlib import Path

import pytest

from prism.agents.experiment import (
    TrainingRequest,
    evaluate,
    load_data,
    run_experiment,
    train_vae,
)
from prism.agents.fallback import extract_training_request
from prism.schemas.config import DataConfig, TrainingConfig, VAEConfig
from prism.schemas.results import EvalMetrics, ExperimentResult

_DATA_DIR = Path(__file__).parent / "fixtures"

_FAST_CFG = VAEConfig(
    training=TrainingConfig(latent_dim=8, hidden_dim=32, lr=1e-2, epochs=2, batch_size=8, kl_weight=0.1),
    data=DataConfig(data_dir=_DATA_DIR, max_seq_len=16),
)

_SAMPLE_RESULT = ExperimentResult(
    config=TrainingConfig(latent_dim=8, hidden_dim=32, lr=1e-2, epochs=2, batch_size=8, kl_weight=0.1),
    metrics=[
        EvalMetrics(reconstruction_loss=0.5, kl_loss=0.1, total_loss=0.6, epoch=0),
        EvalMetrics(reconstruction_loss=0.3, kl_loss=0.08, total_loss=0.38, epoch=1),
    ],
    best_epoch=1,
    timestamp=datetime(2026, 1, 1, 12, 0, 0),
)


# ---------------------------------------------------------------------------
# Tool: load_data
# ---------------------------------------------------------------------------


def test_load_data_returns_positive_count() -> None:
    count = load_data(_DATA_DIR)
    assert count > 0


def test_load_data_missing_dir_raises(tmp_path: Path) -> None:
    empty = tmp_path / "nonexistent"
    with pytest.raises(FileNotFoundError):
        load_data(empty)


# ---------------------------------------------------------------------------
# Tool: train_vae
# ---------------------------------------------------------------------------


def test_train_vae_returns_experiment_result() -> None:
    result = train_vae(_FAST_CFG)
    assert isinstance(result, ExperimentResult)
    assert len(result.metrics) == 2
    assert result.best_epoch in range(2)


def test_train_vae_metrics_are_positive() -> None:
    result = train_vae(_FAST_CFG)
    for m in result.metrics:
        assert m.total_loss > 0.0
        assert m.reconstruction_loss > 0.0


# ---------------------------------------------------------------------------
# Tool: evaluate
# ---------------------------------------------------------------------------


def test_evaluate_returns_expected_keys() -> None:
    metrics = evaluate(_SAMPLE_RESULT)
    assert "best_total_loss" in metrics
    assert "best_recon_loss" in metrics
    assert "best_kl_loss" in metrics
    assert "best_epoch" in metrics


def test_evaluate_values_match_best_epoch() -> None:
    metrics = evaluate(_SAMPLE_RESULT)
    best = _SAMPLE_RESULT.metrics[_SAMPLE_RESULT.best_epoch]
    assert metrics["best_total_loss"] == pytest.approx(best.total_loss)
    assert metrics["best_epoch"] == float(_SAMPLE_RESULT.best_epoch)


# ---------------------------------------------------------------------------
# Fallback: regex extraction
# ---------------------------------------------------------------------------


def test_fallback_extracts_epochs() -> None:
    result = extract_training_request("Please train for 50 epochs on the melody corpus.")
    assert result.epochs == 50


def test_fallback_extracts_latent_dim() -> None:
    result = extract_training_request("Use a latent dim of 64 and hidden dim 256.")
    assert result.latent_dim == 64
    assert result.hidden_dim == 256


def test_fallback_extracts_lr() -> None:
    result = extract_training_request("Set learning rate=0.0005 and batch size 32.")
    assert result.lr == pytest.approx(0.0005)
    assert result.batch_size == 32


def test_fallback_extracts_kl_weight() -> None:
    result = extract_training_request("kl_weight: 0.5")
    assert result.kl_weight == pytest.approx(0.5)


def test_fallback_uses_defaults_on_empty_text() -> None:
    result = extract_training_request("Just train the model.")
    defaults = TrainingRequest()
    assert result.latent_dim == defaults.latent_dim
    assert result.hidden_dim == defaults.hidden_dim
    assert result.lr == pytest.approx(defaults.lr)
    assert result.epochs == defaults.epochs
    assert result.batch_size == defaults.batch_size
    assert result.kl_weight == pytest.approx(defaults.kl_weight)


def test_fallback_returns_training_request_instance() -> None:
    result = extract_training_request("train for 10 epochs")
    assert isinstance(result, TrainingRequest)


# ---------------------------------------------------------------------------
# Agent: run_experiment with TestModel (no real LLM)
# ---------------------------------------------------------------------------


def test_run_experiment_with_test_model() -> None:
    """run_experiment should return a valid ExperimentResult using TestModel."""
    from pydantic_ai.models.test import TestModel  # noqa: PLC0415

    # Suppress pydantic-ai banner in tests
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

    # TestModel returns custom_output_args as the agent output
    test_model = TestModel(
        custom_output_args={
            "latent_dim": 8,
            "hidden_dim": 32,
            "lr": 0.01,
            "epochs": 2,
            "batch_size": 8,
            "kl_weight": 0.1,
            "notes": "test run",
        }
    )

    result = asyncio.run(
        run_experiment(
            request="Quick 2-epoch test run with tiny model",
            data_dir=_DATA_DIR,
            model=test_model,
        )
    )

    assert isinstance(result, ExperimentResult)
    assert len(result.metrics) == 2
    assert result.best_epoch in range(2)
    assert result.notes == "test run"


def test_run_experiment_result_has_valid_config() -> None:
    """Config in result should match the parsed TrainingRequest."""
    from pydantic_ai.models.test import TestModel  # noqa: PLC0415

    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

    test_model = TestModel(
        custom_output_args={
            "latent_dim": 16,
            "hidden_dim": 64,
            "lr": 0.001,
            "epochs": 2,
            "batch_size": 8,
            "kl_weight": 0.5,
            "notes": "",
        }
    )

    result = asyncio.run(
        run_experiment(
            request="Experiment with latent dim 16",
            data_dir=_DATA_DIR,
            model=test_model,
        )
    )

    assert result.config.latent_dim == 16
    assert result.config.hidden_dim == 64
    assert result.config.kl_weight == pytest.approx(0.5)

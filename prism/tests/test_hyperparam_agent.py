"""Tests for hyperparam_agent — format_experiment_history and suggest_hyperparams."""

import os
import os; os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic_ai.models.test import TestModel

from prism.agents.experiment_log import (
    ExperimentLog,
    new_experiment_id,
    save_experiment,
)
from prism.agents.hyperparam_agent import (
    HyperparamSuggestion,
    format_experiment_history,
    suggest_hyperparams,
)
from prism.schemas.config import DataConfig, TrainingConfig
from prism.schemas.results import EvalMetrics, ExperimentResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_result(
    total_loss: float = 0.42,
    timestamp: datetime | None = None,
    latent_dim: int = 32,
    hidden_dim: int = 128,
    lr: float = 1e-3,
    epochs: int = 10,
    kl_weight: float = 1.0,
) -> ExperimentResult:
    ts = timestamp or datetime.now(tz=timezone.utc)
    cfg = TrainingConfig(
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        lr=lr,
        epochs=epochs,
        kl_weight=kl_weight,
    )
    return ExperimentResult(
        config=cfg,
        data_config=DataConfig(data_dir=Path("/tmp/data")),
        metrics=[
            EvalMetrics(
                reconstruction_loss=0.30,
                kl_loss=0.12,
                total_loss=total_loss,
                epoch=1,
            ),
            EvalMetrics(
                reconstruction_loss=0.25,
                kl_loss=0.10,
                total_loss=total_loss - 0.05,
                epoch=2,
            ),
        ],
        best_epoch=2,
        timestamp=ts,
        notes="test run",
    )


def _make_log(
    total_loss: float = 0.42,
    timestamp: datetime | None = None,
) -> ExperimentLog:
    return ExperimentLog(
        experiment_id=new_experiment_id(),
        run_duration_seconds=15.0,
        provider="ollama/mistral",
        result=_make_result(total_loss=total_loss, timestamp=timestamp),
    )


# ---------------------------------------------------------------------------
# format_experiment_history
# ---------------------------------------------------------------------------


def test_format_experiment_history_empty(tmp_path: Path) -> None:
    result = format_experiment_history(tmp_path)
    assert "no experiments" in result.lower() or "no experiment" in result.lower()


def test_format_experiment_history_missing_dir(tmp_path: Path) -> None:
    missing = tmp_path / "nothing_here"
    result = format_experiment_history(missing)
    assert "no experiments" in result.lower() or "no experiment" in result.lower()


def test_format_experiment_history_with_data(tmp_path: Path) -> None:
    log = _make_log(
        total_loss=0.55,
        timestamp=datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc),
    )
    save_experiment(log, tmp_path)

    summary = format_experiment_history(tmp_path)

    # short experiment ID present
    assert log.experiment_id[:8] in summary
    # provider present
    assert "ollama/mistral" in summary
    # config values present
    assert "latent_dim=32" in summary
    assert "hidden_dim=128" in summary
    # loss value present (best_loss of epoch 2 = 0.55 - 0.05 = 0.50)
    assert "best_loss=" in summary
    # notes included
    assert "test run" in summary


def test_format_experiment_history_multiple_sorted(tmp_path: Path) -> None:
    t_old = datetime(2024, 1, 1, tzinfo=timezone.utc)
    t_new = datetime(2024, 12, 1, tzinfo=timezone.utc)

    log_old = _make_log(total_loss=0.8, timestamp=t_old)
    log_new = _make_log(total_loss=0.3, timestamp=t_new)

    save_experiment(log_old, tmp_path)
    save_experiment(log_new, tmp_path)

    summary = format_experiment_history(tmp_path)

    # newest first — newer ID should appear before older ID in the string
    pos_new = summary.index(log_new.experiment_id[:8])
    pos_old = summary.index(log_old.experiment_id[:8])
    assert pos_new < pos_old


# ---------------------------------------------------------------------------
# suggest_hyperparams
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_suggest_hyperparams_returns_suggestion(tmp_path: Path) -> None:
    log = _make_log()
    save_experiment(log, tmp_path)

    test_model = TestModel(
        custom_output_args={
            "latent_dim": 64,
            "hidden_dim": 256,
            "lr": 5e-4,
            "epochs": 20,
            "batch_size": 32,
            "kl_weight": 0.5,
            "reasoning": "Doubling latent and hidden dims to increase capacity.",
            "expected_improvement": "Lower reconstruction loss due to higher capacity.",
        }
    )

    suggestion = await suggest_hyperparams(tmp_path, model=test_model)
    assert isinstance(suggestion, HyperparamSuggestion)
    assert suggestion.latent_dim == 64
    assert suggestion.hidden_dim == 256
    assert suggestion.lr == pytest.approx(5e-4)
    assert suggestion.epochs == 20
    assert suggestion.batch_size == 32
    assert suggestion.kl_weight == pytest.approx(0.5)


@pytest.mark.anyio
async def test_suggestion_has_reasoning(tmp_path: Path) -> None:
    test_model = TestModel(
        custom_output_args={
            "latent_dim": 32,
            "hidden_dim": 128,
            "lr": 1e-3,
            "epochs": 10,
            "batch_size": 16,
            "kl_weight": 1.0,
            "reasoning": "Starting with baseline defaults for a first run.",
            "expected_improvement": "Establishes a baseline reconstruction loss.",
        }
    )

    suggestion = await suggest_hyperparams(tmp_path, model=test_model)
    assert isinstance(suggestion.reasoning, str)
    assert len(suggestion.reasoning) > 0
    assert isinstance(suggestion.expected_improvement, str)
    assert len(suggestion.expected_improvement) > 0


@pytest.mark.anyio
async def test_suggest_hyperparams_empty_dir(tmp_path: Path) -> None:
    """Should handle empty dir gracefully — passes 'no experiments' message to LLM."""
    test_model = TestModel(
        custom_output_args={
            "latent_dim": 32,
            "hidden_dim": 128,
            "lr": 1e-3,
            "epochs": 10,
            "batch_size": 16,
            "kl_weight": 1.0,
            "reasoning": "No prior experiments; using sensible defaults.",
            "expected_improvement": "Baseline to compare against future runs.",
        }
    )

    suggestion = await suggest_hyperparams(tmp_path, model=test_model)
    assert isinstance(suggestion, HyperparamSuggestion)
    assert suggestion.latent_dim > 0

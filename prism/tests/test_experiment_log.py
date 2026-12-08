"""Tests for experiment_log — save/load, list, best."""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from prism.agents.experiment_log import (
    ExperimentLog,
    best_experiment,
    list_experiments,
    load_experiment,
    new_experiment_id,
    save_experiment,
)
from prism.schemas.config import DataConfig, TrainingConfig
from prism.schemas.results import EvalMetrics, ExperimentResult


def _make_result(
    total_loss: float = 0.5,
    timestamp: datetime | None = None,
) -> ExperimentResult:
    ts = timestamp or datetime.now(tz=timezone.utc)
    return ExperimentResult(
        config=TrainingConfig(),
        data_config=DataConfig(data_dir=Path("/tmp/data")),
        metrics=[
            EvalMetrics(reconstruction_loss=0.3, kl_loss=0.2, total_loss=total_loss, epoch=1)
        ],
        best_epoch=1,
        timestamp=ts,
    )


def _make_log(
    total_loss: float = 0.5,
    timestamp: datetime | None = None,
    provider: str = "ollama/mistral",
) -> ExperimentLog:
    return ExperimentLog(
        experiment_id=new_experiment_id(),
        run_duration_seconds=12.3,
        provider=provider,
        result=_make_result(total_loss=total_loss, timestamp=timestamp),
    )


# --- schema validation ---


def test_experiment_log_validates() -> None:
    log = _make_log()
    assert log.run_duration_seconds == pytest.approx(12.3)
    assert log.provider == "ollama/mistral"
    assert len(log.experiment_id) == 36  # UUID format


# --- save + load roundtrip ---


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    log = _make_log()
    path = save_experiment(log, tmp_path)
    assert path.exists()
    loaded = load_experiment(path)
    assert loaded.experiment_id == log.experiment_id
    assert loaded.provider == log.provider
    assert loaded.run_duration_seconds == pytest.approx(log.run_duration_seconds)
    assert loaded.result.best_epoch == log.result.best_epoch


def test_save_creates_dir(tmp_path: Path) -> None:
    subdir = tmp_path / "nested" / "experiments"
    log = _make_log()
    path = save_experiment(log, subdir)
    assert path.exists()
    assert path.parent == subdir


def test_save_filename_matches_id(tmp_path: Path) -> None:
    log = _make_log()
    path = save_experiment(log, tmp_path)
    assert path.name == f"{log.experiment_id}.json"


# --- list_experiments ---


def test_list_experiments_sorted_newest_first(tmp_path: Path) -> None:
    t1 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    t2 = datetime(2024, 6, 1, tzinfo=timezone.utc)
    t3 = datetime(2024, 12, 1, tzinfo=timezone.utc)

    log_old = _make_log(timestamp=t1)
    log_mid = _make_log(timestamp=t2)
    log_new = _make_log(timestamp=t3)

    for log in [log_old, log_new, log_mid]:
        save_experiment(log, tmp_path)

    results = list_experiments(tmp_path)
    assert len(results) == 3
    assert results[0].result.timestamp == t3
    assert results[1].result.timestamp == t2
    assert results[2].result.timestamp == t1


def test_list_experiments_empty_dir(tmp_path: Path) -> None:
    assert list_experiments(tmp_path) == []


def test_list_experiments_missing_dir(tmp_path: Path) -> None:
    missing = tmp_path / "no_such_dir"
    assert list_experiments(missing) == []


# --- best_experiment ---


def test_best_experiment_returns_lowest_loss(tmp_path: Path) -> None:
    log_hi = _make_log(total_loss=0.9)
    log_lo = _make_log(total_loss=0.1)
    log_mid = _make_log(total_loss=0.5)

    for log in [log_hi, log_lo, log_mid]:
        save_experiment(log, tmp_path)

    best = best_experiment(tmp_path)
    assert best is not None
    assert best.experiment_id == log_lo.experiment_id


def test_best_experiment_empty_returns_none(tmp_path: Path) -> None:
    assert best_experiment(tmp_path) is None

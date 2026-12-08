"""Experiment logging — serialise/deserialise ExperimentResult to JSON."""

import json
import uuid
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from prism.schemas.results import ExperimentResult


class ExperimentLog(BaseModel):
    experiment_id: str
    run_duration_seconds: float
    provider: str
    result: ExperimentResult


def save_experiment(log: ExperimentLog, experiments_dir: Path) -> Path:
    """Serialise log to {experiments_dir}/{experiment_id}.json. Returns path written."""
    experiments_dir.mkdir(parents=True, exist_ok=True)
    path = experiments_dir / f"{log.experiment_id}.json"
    path.write_text(log.model_dump_json(indent=2))
    return path


def load_experiment(path: Path) -> ExperimentLog:
    """Deserialise an ExperimentLog from JSON."""
    return ExperimentLog.model_validate_json(path.read_text())


def list_experiments(experiments_dir: Path) -> list[ExperimentLog]:
    """Load all experiments in dir, sorted by timestamp (newest first)."""
    if not experiments_dir.exists():
        return []
    logs = [load_experiment(p) for p in experiments_dir.glob("*.json")]
    return sorted(logs, key=lambda log: log.result.timestamp, reverse=True)


def best_experiment(experiments_dir: Path) -> ExperimentLog | None:
    """Return the experiment with the lowest best total_loss, or None if empty."""
    logs = list_experiments(experiments_dir)
    if not logs:
        return None

    def _best_total_loss(log: ExperimentLog) -> float:
        best = log.result.best_epoch
        for m in log.result.metrics:
            if m.epoch == best:
                return m.total_loss
        # fallback: min across all metrics
        return min(m.total_loss for m in log.result.metrics)

    return min(logs, key=_best_total_loss)


def new_experiment_id() -> str:
    """Generate a new UUID experiment ID."""
    return str(uuid.uuid4())

"""Tests for prism/mcp/memory.py — RAG memory module."""

import uuid
from datetime import datetime
from pathlib import Path

import pytest

from prism.agents.experiment_log import ExperimentLog
from prism.mcp.memory import ExperimentMemory, format_experiment_text
from prism.schemas.config import TrainingConfig
from prism.schemas.results import EvalMetrics, ExperimentResult


def _make_log(
    latent_dim: int = 32,
    lr: float = 1e-3,
    best_loss: float = 0.5,
    notes: str = "",
) -> ExperimentLog:
    return ExperimentLog(
        experiment_id=str(uuid.uuid4()),
        run_duration_seconds=10.0,
        provider="test",
        result=ExperimentResult(
            config=TrainingConfig(latent_dim=latent_dim, lr=lr, epochs=2),
            metrics=[
                EvalMetrics(
                    reconstruction_loss=best_loss * 0.8,
                    kl_loss=best_loss * 0.2,
                    total_loss=best_loss,
                    epoch=0,
                )
            ],
            best_epoch=0,
            timestamp=datetime.now(),
            notes=notes,
        ),
    )


def test_format_experiment_text() -> None:
    log = _make_log(latent_dim=64, lr=0.01, best_loss=0.3, notes="high lr run")
    text = format_experiment_text(log)
    assert "latent_dim=64" in text
    assert "lr=0.01" in text
    assert "best_loss=0.3000" in text
    assert "notes=high lr run" in text
    assert "hidden_dim=" in text


def test_add_to_memory_stores_embedding() -> None:
    mem = ExperimentMemory()
    assert len(mem._store) == 0
    mem.add_to_memory(_make_log())
    assert len(mem._store) == 1
    mem.add_to_memory(_make_log(latent_dim=64))
    assert len(mem._store) == 2


def test_search_empty_memory() -> None:
    mem = ExperimentMemory()
    results = mem.search("high learning rate")
    assert results == []


def test_add_and_search_roundtrip() -> None:
    mem = ExperimentMemory()
    # Use notes that are semantically distinct so the query has a clear winner
    small_model = _make_log(latent_dim=8, notes="tiny model minimal capacity underfitting")
    large_model = _make_log(latent_dim=256, notes="giant model maximum capacity overfitting")
    high_lr = _make_log(lr=0.5, notes="aggressive high learning rate rapid convergence lr=0.5")

    for log in [small_model, large_model, high_lr]:
        mem.add_to_memory(log)

    results = mem.search("aggressive high learning rate lr=0.5", top_k=3)
    assert len(results) == 3
    # High-lr experiment should rank first — its notes uniquely match the query
    assert results[0].experiment_id == high_lr.experiment_id


def test_search_respects_top_k() -> None:
    mem = ExperimentMemory()
    for i in range(5):
        mem.add_to_memory(_make_log(latent_dim=16 * (i + 1), notes=f"experiment {i}"))
    results = mem.search("latent space", top_k=2)
    assert len(results) == 2


def test_save_and_load(tmp_path: Path) -> None:
    mem = ExperimentMemory()
    log_a = _make_log(latent_dim=32, notes="baseline run")
    log_b = _make_log(latent_dim=128, notes="large model run")
    mem.add_to_memory(log_a)
    mem.add_to_memory(log_b)

    save_path = tmp_path / "memory.json"
    mem.save(save_path)
    assert save_path.exists()

    loaded = ExperimentMemory.load(save_path)
    assert len(loaded._store) == 2

    results = loaded.search("large model", top_k=1)
    assert len(results) == 1
    assert results[0].experiment_id == log_b.experiment_id

"""Integration tests for MCP memory tools — search_memory and remember_experiment."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

import pytest

from prism.agents.experiment_log import ExperimentLog, save_experiment
from prism.mcp import create_server
from prism.schemas.config import TrainingConfig
from prism.schemas.results import EvalMetrics, ExperimentResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_experiment_log(experiment_id: str = "test-exp-001") -> ExperimentLog:
    """Create a minimal but valid ExperimentLog for testing."""
    config = TrainingConfig(
        latent_dim=16,
        hidden_dim=64,
        lr=1e-3,
        epochs=5,
        batch_size=8,
        kl_weight=0.5,
    )
    metrics = [
        EvalMetrics(reconstruction_loss=0.9, kl_loss=0.1, total_loss=1.0, epoch=0),
        EvalMetrics(reconstruction_loss=0.5, kl_loss=0.08, total_loss=0.58, epoch=1),
        EvalMetrics(reconstruction_loss=0.3, kl_loss=0.06, total_loss=0.36, epoch=2),
    ]
    result = ExperimentResult(
        config=config,
        metrics=metrics,
        best_epoch=2,
        timestamp=datetime(2026, 1, 1, 12, 0, 0),
        notes="low latent dim test",
    )
    return ExperimentLog(
        experiment_id=experiment_id,
        run_duration_seconds=10.5,
        provider="test",
        result=result,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def reset_memory():
    """Reset module-level memory before each test to ensure isolation."""
    import prism.mcp.server as srv  # noqa: PLC0415

    srv._memory = None  # noqa: SLF001
    yield
    srv._memory = None  # noqa: SLF001


@pytest.fixture
def server():
    return create_server()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_search_memory_empty(server):
    """Searching with no experiments remembered returns a 'no results' message."""
    result = asyncio.run(server.call_tool("search_memory", {"query": "low latent dim"}))
    text = result.content[0].text
    assert "no results" in text.lower() or "empty" in text.lower()


def test_remember_nonexistent_experiment(server, tmp_path):
    """Trying to remember a missing experiment returns an error without crashing."""
    result = asyncio.run(
        server.call_tool(
            "remember_experiment",
            {"experiment_id": "does-not-exist", "experiments_dir": str(tmp_path)},
        )
    )
    text = result.content[0].text
    assert "error" in text.lower() or "not found" in text.lower()


def test_remember_and_search_roundtrip(server, tmp_path):
    """Save an experiment, remember it, then search for it — it should appear in results."""
    log = _make_experiment_log("roundtrip-exp")
    save_experiment(log, tmp_path)

    # Remember the experiment
    remember_result = asyncio.run(
        server.call_tool(
            "remember_experiment",
            {"experiment_id": "roundtrip-exp", "experiments_dir": str(tmp_path)},
        )
    )
    remember_text = remember_result.content[0].text
    assert "added to memory" in remember_text.lower()

    # Search for it by a query that matches its config text
    search_result = asyncio.run(
        server.call_tool(
            "search_memory",
            {"query": "low latent dim small hidden size", "top_k": 3},
        )
    )
    search_text = search_result.content[0].text
    assert "roundtrip-exp" in search_text
    assert "0.36" in search_text or "0.3600" in search_text  # best_loss


def test_remember_adds_to_existing_memory(server, tmp_path):
    """Remembering two experiments accumulates both in memory."""
    log1 = _make_experiment_log("exp-alpha")
    log2 = _make_experiment_log("exp-beta")
    save_experiment(log1, tmp_path)
    save_experiment(log2, tmp_path)

    asyncio.run(
        server.call_tool(
            "remember_experiment",
            {"experiment_id": "exp-alpha", "experiments_dir": str(tmp_path)},
        )
    )
    result = asyncio.run(
        server.call_tool(
            "remember_experiment",
            {"experiment_id": "exp-beta", "experiments_dir": str(tmp_path)},
        )
    )
    # Second call should report 2 total in memory
    assert "2 total" in result.content[0].text

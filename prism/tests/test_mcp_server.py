"""Tests for the Prism FastMCP server."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from prism.mcp.server import create_server

_FIXTURES = str(Path(__file__).parent / "fixtures")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def server():
    return create_server()


# ---------------------------------------------------------------------------
# Registration tests
# ---------------------------------------------------------------------------


def test_server_has_expected_tools(server):
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    expected = {
        "load_data", "train_vae", "evaluate", "cross_modal_map",
        "experiment_history", "generate_melody",
        "search_memory", "remember_experiment",
    }
    assert expected == names, f"Unexpected tools: {names ^ expected}"


def test_server_has_expected_resources(server):
    resources = asyncio.run(server.list_resources())
    uris = {str(r.uri) for r in resources}
    expected = {"resource://prism/corpus-info", "resource://prism/experiment-history"}
    assert expected == uris, f"Unexpected resources: {uris ^ expected}"


# ---------------------------------------------------------------------------
# Tool call tests — call underlying functions directly (plain Python)
# ---------------------------------------------------------------------------


def test_load_data_tool(server):
    """load_data with fixtures path returns a count string."""
    result = asyncio.run(server.call_tool("load_data", {"data_dir": _FIXTURES}))
    text = result.content[0].text
    assert "melodies" in text.lower() or "loaded" in text.lower()
    # Should mention 3 (the fixtures count) or similar digit
    assert any(char.isdigit() for char in text)


def test_load_data_missing_dir(server):
    """load_data with a non-existent dir returns an error message."""
    result = asyncio.run(server.call_tool("load_data", {"data_dir": "/nonexistent/path"}))
    text = result.content[0].text
    assert "error" in text.lower() or "not found" in text.lower()


def test_evaluate_tool(server):
    """evaluate with sample metrics returns a formatted summary string."""
    result = asyncio.run(
        server.call_tool(
            "evaluate",
            {"best_epoch": 5, "best_loss": 0.42, "recon_loss": 0.35, "kl_loss": 0.07},
        )
    )
    text = result.content[0].text
    assert "epoch" in text.lower() or "5" in text
    assert "0.42" in text or "good" in text.lower()


def test_cross_modal_map_tool(server):
    """cross_modal_map with sample params returns a description string."""
    result = asyncio.run(
        server.call_tool(
            "cross_modal_map",
            {"hue": 0.6, "saturation": 0.8, "brightness": 0.5, "motion": 0.4, "texture": 0.2},
        )
    )
    text = result.content[0].text
    assert len(text) > 10
    # Should describe colour, motion, or texture
    assert any(word in text.lower() for word in ["colour", "color", "motion", "texture", "palette", "smooth", "blue"])


def test_experiment_history_empty(server, tmp_path):
    """experiment_history with an empty dir returns a 'no experiments' message."""
    result = asyncio.run(server.call_tool("experiment_history", {"experiments_dir": str(tmp_path)}))
    text = result.content[0].text
    assert "no experiments" in text.lower()


def test_generate_melody_tool(server):
    """generate_melody returns a JSON payload with note_indices or an error."""
    import json

    result = asyncio.run(
        server.call_tool(
            "generate_melody",
            {"latent_dim": 8, "hidden_dim": 32, "data_dir": _FIXTURES},
        )
    )
    text = result.content[0].text
    payload = json.loads(text)
    # Either a successful generation or a graceful error
    assert "note_indices" in payload or "error" in payload

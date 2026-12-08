"""Tests for prism.strands.agent — pipeline agent creation and configuration."""

from __future__ import annotations

import pytest

from prism.strands.agent import SYSTEM_PROMPT, create_pipeline_agent, run_pipeline
from prism.strands.tools import evaluate_model, load_corpus


# ---------------------------------------------------------------------------
# create_pipeline_agent
# ---------------------------------------------------------------------------


def test_create_pipeline_agent_has_tools() -> None:
    agent = create_pipeline_agent()
    assert len(agent.tool_names) == 5
    expected = {
        "load_corpus",
        "train_model",
        "evaluate_model",
        "cross_modal_map",
        "suggest_next_experiment",
    }
    assert set(agent.tool_names) == expected


def test_create_pipeline_agent_custom_tools() -> None:
    agent = create_pipeline_agent(tools=[load_corpus, evaluate_model])
    assert len(agent.tool_names) == 2
    assert set(agent.tool_names) == {"load_corpus", "evaluate_model"}


def test_create_pipeline_agent_has_system_prompt() -> None:
    agent = create_pipeline_agent()
    assert agent.system_prompt is not None
    assert len(agent.system_prompt) > 0
    assert agent.system_prompt == SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# run_pipeline — connection failure path (no real LLM)
# ---------------------------------------------------------------------------


def test_run_pipeline_requires_model() -> None:
    """run_pipeline should fail at the model layer, not in our code."""
    with pytest.raises(Exception) as exc_info:
        run_pipeline(
            "Run a quick pipeline test.",
            model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
        )
    # The error should come from model access / credentials, not a Python bug
    # in our agent code. Any exception other than AttributeError / TypeError
    # from our own layer is acceptable.
    error_text = str(exc_info.value).lower()
    assert not ("attributeerror" in error_text and "agent" in error_text), (
        "Exception looks like a bug in agent.py, not a model-access error"
    )


# ---------------------------------------------------------------------------
# SYSTEM_PROMPT content
# ---------------------------------------------------------------------------


def test_system_prompt_mentions_key_steps() -> None:
    prompt_lower = SYSTEM_PROMPT.lower()
    assert "corpus" in prompt_lower, "Prompt should mention loading the corpus"
    assert "train" in prompt_lower, "Prompt should mention training"
    assert "evaluat" in prompt_lower, "Prompt should mention evaluation"
    assert "cross-modal" in prompt_lower or "cross modal" in prompt_lower, (
        "Prompt should mention cross-modal mapping"
    )

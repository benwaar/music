"""Strands pipeline agent for the Prism melody VAE project."""

from __future__ import annotations

from strands import Agent

from prism.strands.observability import configure_observability
from prism.strands.tools import (
    cross_modal_map,
    evaluate_model,
    load_corpus,
    suggest_next_experiment,
    train_model,
)

SYSTEM_PROMPT = """You are an ML pipeline assistant for the Prism melody VAE project.

Your job is to orchestrate the full training pipeline in this order:

1. **Check experiment history** — call suggest_next_experiment to see what has been tried
   before and avoid repeating configurations.
2. **Load the melody corpus** — call load_corpus first to verify data is available.
3. **Train the VAE** — call train_model with appropriate hyperparameters, guided by
   the experiment history. Start with latent_dim=16, hidden_dim=64, lr=1e-3, epochs=10,
   batch_size=8, kl_weight=0.5 if no history exists.
4. **Evaluate the results** — call evaluate_model with the best_epoch and loss values
   returned by train_model.
5. **Describe the cross-modal visual mapping** — call cross_modal_map to describe what
   the trained latent space implies about the visual world. Use representative values
   derived from the evaluation quality (e.g. lower loss → more vivid, brighter mapping).

Always explain your reasoning at each step. If training fails, report the error and
suggest a fix. Never repeat a hyperparameter configuration that already exists in the
experiment history.
"""

_DEFAULT_TOOLS = [
    load_corpus,
    train_model,
    evaluate_model,
    cross_modal_map,
    suggest_next_experiment,
]


def create_pipeline_agent(
    model_id: str = "us.anthropic.claude-sonnet-4-20250514-v1:0",
    tools: list | None = None,
) -> Agent:
    """Create a Strands Agent wired up for the Prism pipeline.

    Args:
        model_id: Bedrock or Anthropic model ID.
        tools:    Tool list override — defaults to all 5 Prism tools.

    Returns:
        A configured Strands Agent.
    """
    configure_observability(service_name="prism", enable_logfire=False)

    return Agent(
        model=model_id,
        system_prompt=SYSTEM_PROMPT,
        tools=tools if tools is not None else _DEFAULT_TOOLS,
    )


def run_pipeline(
    request: str,
    model_id: str | None = None,
    tools: list | None = None,
) -> dict:
    """Run the Prism pipeline agent synchronously.

    Args:
        request:  User request / task description.
        model_id: Optional model override.
        tools:    Optional tool override for testing.

    Returns:
        ``{"response": str, "tool_calls": int}``
    """
    kwargs: dict = {}
    if model_id is not None:
        kwargs["model_id"] = model_id
    if tools is not None:
        kwargs["tools"] = tools

    agent = create_pipeline_agent(**kwargs)
    result = agent(request)

    response_text = str(result)
    tool_call_count = 0
    if hasattr(result, "metrics"):
        summary = result.metrics.get_summary()
        tool_call_count = sum(summary.get("tool_usage", {}).values())

    return {"response": response_text, "tool_calls": tool_call_count}

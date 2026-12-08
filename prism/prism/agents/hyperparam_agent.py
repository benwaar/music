"""Hyperparam Agent — reads past experiment logs and suggests next hyperparameters.

Uses PydanticAI with structured output to propose the next configuration to try,
based on the history of previous experiment results.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel
from pydantic_ai import Agent, models

from prism.agents.experiment_log import list_experiments
from prism.agents.provider import get_model

_SYSTEM_PROMPT = """\
You are an ML hyperparameter tuning assistant for a melody VAE (Variational Autoencoder).

Your job is to analyse past experiment results and suggest the next set of hyperparameters
to try in order to improve model performance (lower total_loss).

Guidelines:
- Prefer small, targeted changes over large sweeps.
- If no experiments exist yet, suggest sensible starting defaults.
- Consider the relationship between latent_dim, hidden_dim, and model capacity.
- Learning rate and kl_weight are the most sensitive parameters — change them carefully.
- Explain your reasoning clearly so the user can learn from the suggestion.
"""


class HyperparamSuggestion(BaseModel):
    """Structured hyperparameter suggestion from the tuning agent."""

    latent_dim: int
    hidden_dim: int
    lr: float
    epochs: int
    batch_size: int
    kl_weight: float
    reasoning: str
    expected_improvement: str


def format_experiment_history(experiments_dir: Path) -> str:
    """Format past experiment logs as a readable summary string for the LLM.

    Args:
        experiments_dir: Directory containing experiment JSON files.

    Returns:
        A human-readable summary of past experiments, or a message if none exist.
    """
    experiments = list_experiments(experiments_dir)
    if not experiments:
        return "No experiments have been run yet. Suggest sensible starting hyperparameters for a melody VAE."

    lines: list[str] = ["Past experiment results (newest first):\n"]
    for log in experiments:
        short_id = log.experiment_id[:8]
        cfg = log.result.config
        best_metrics = next(
            (m for m in log.result.metrics if m.epoch == log.result.best_epoch),
            log.result.metrics[-1] if log.result.metrics else None,
        )
        best_loss = best_metrics.total_loss if best_metrics else float("nan")
        best_recon = best_metrics.reconstruction_loss if best_metrics else float("nan")
        best_kl = best_metrics.kl_loss if best_metrics else float("nan")

        lines.append(
            f"- [{short_id}] {log.result.timestamp.strftime('%Y-%m-%d %H:%M')}"
            f" | provider={log.provider}"
            f" | latent_dim={cfg.latent_dim} hidden_dim={cfg.hidden_dim}"
            f" lr={cfg.lr} epochs={cfg.epochs} batch={cfg.batch_size} kl_weight={cfg.kl_weight}"
            f" | best_loss={best_loss:.4f} (recon={best_recon:.4f} kl={best_kl:.4f})"
            f" at epoch {log.result.best_epoch}"
        )
        if log.result.notes:
            lines.append(f"  notes: {log.result.notes}")

    lines.append("\nSuggest the next hyperparameters to try.")
    return "\n".join(lines)


async def suggest_hyperparams(
    experiments_dir: Path,
    model: models.Model | None = None,
) -> HyperparamSuggestion:
    """Suggest the next hyperparameters to try based on past experiment history.

    Args:
        experiments_dir: Directory containing experiment JSON files.
        model: pydantic-ai Model to use. Defaults to the env-configured provider.

    Returns:
        A structured HyperparamSuggestion with values and reasoning.
    """
    _model = model or get_model()
    history = format_experiment_history(experiments_dir)

    agent: Agent[None, HyperparamSuggestion] = Agent(
        model=_model,
        output_type=HyperparamSuggestion,
        system_prompt=_SYSTEM_PROMPT,
    )

    run_result = await agent.run(history)
    return run_result.output

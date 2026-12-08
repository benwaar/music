"""Demo: hyperparam agent — shows history formatting and structured output.

Runs the agent with pydantic_ai TestModel (no real LLM or API key needed).
If no experiments exist in the default dir, creates 2 sample experiments
in a temp directory so the history formatter has something to show.

Usage:
    python -m prism.demo.suggest_hyperparams
"""

from __future__ import annotations

import asyncio
import tempfile
from datetime import datetime
from pathlib import Path

from prism.agents.experiment_log import ExperimentLog, save_experiment
from prism.agents.hyperparam_agent import HyperparamSuggestion, format_experiment_history, suggest_hyperparams
from prism.schemas.config import TrainingConfig
from prism.schemas.results import EvalMetrics, ExperimentResult

_SEP = "─" * 60


def _make_sample_log(
    experiment_id: str,
    latent_dim: int,
    hidden_dim: int,
    lr: float,
    kl_weight: float,
    losses: list[float],
    notes: str = "",
    provider: str = "demo",
) -> ExperimentLog:
    """Build a minimal ExperimentLog for demo purposes."""
    metrics = [
        EvalMetrics(
            epoch=i,
            reconstruction_loss=round(loss * 0.78, 4),
            kl_loss=round(loss * 0.22, 4),
            total_loss=round(loss, 4),
        )
        for i, loss in enumerate(losses)
    ]
    best_epoch = losses.index(min(losses))
    result = ExperimentResult(
        config=TrainingConfig(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            lr=lr,
            epochs=len(losses),
            batch_size=16,
            kl_weight=kl_weight,
        ),
        metrics=metrics,
        best_epoch=best_epoch,
        timestamp=datetime.now(),
        notes=notes,
    )
    return ExperimentLog(
        experiment_id=experiment_id,
        run_duration_seconds=15.0,
        provider=provider,
        result=result,
    )


def _prepare_experiments_dir() -> Path:
    """Return the default experiments dir, creating sample data if empty."""
    default_dir = Path(__file__).parent.parent.parent / "_data" / "experiments"
    if default_dir.exists() and any(default_dir.glob("*.json")):
        return default_dir

    # No real experiments — create 2 samples in a temp dir so we can demo history
    tmp = Path(tempfile.mkdtemp(prefix="prism_demo_"))
    print(f"  (No real experiments found — using sample data in {tmp})")

    sample_a = _make_sample_log(
        experiment_id="demo-aaaa-1111",
        latent_dim=16,
        hidden_dim=64,
        lr=1e-3,
        kl_weight=1.0,
        losses=[0.8532, 0.7210, 0.6450, 0.5987, 0.5801],
        notes="baseline run, default hyperparams",
    )
    sample_b = _make_sample_log(
        experiment_id="demo-bbbb-2222",
        latent_dim=32,
        hidden_dim=128,
        lr=5e-4,
        kl_weight=0.5,
        losses=[0.7901, 0.6420, 0.5230, 0.4780, 0.4601, 0.4512],
        notes="larger model, lower lr — better recon",
    )
    save_experiment(sample_a, tmp)
    save_experiment(sample_b, tmp)
    return tmp


async def main() -> None:
    print("=== Prism Hyperparam Agent Demo ===\n")

    # --- Step 1: format history ---
    print("Step 1: Preparing experiment history")
    experiments_dir = _prepare_experiments_dir()
    history_text = format_experiment_history(experiments_dir)

    print(_SEP)
    print("PROMPT TEXT SENT TO LLM:")
    print(_SEP)
    print(history_text)
    print(_SEP)

    # --- Step 2: show output schema ---
    print("\nStep 2: Structured output schema (HyperparamSuggestion)")
    for field_name, field_info in HyperparamSuggestion.model_fields.items():
        annotation = field_info.annotation
        print(f"  {field_name}: {annotation}")

    # --- Step 3: run agent with TestModel ---
    print("\nStep 3: Running agent with TestModel (no real LLM)")

    # TestModel returns a fixed structured response via custom_result_args.
    # For pydantic_ai output_type, the agent wraps the return in an internal
    # "result" tool — custom_result_args must match the model's field names.
    try:
        from pydantic_ai.models.test import TestModel  # noqa: PLC0415

        mock_suggestion = {
            "latent_dim": 32,
            "hidden_dim": 128,
            "lr": 0.0003,
            "epochs": 20,
            "batch_size": 16,
            "kl_weight": 0.3,
            "reasoning": (
                "Previous runs show that larger hidden_dim (128 vs 64) improves "
                "reconstruction loss. Reducing kl_weight to 0.3 should help the "
                "model prioritise reconstruction quality. Lower lr (3e-4) with "
                "more epochs allows finer convergence."
            ),
            "expected_improvement": "Total loss expected to drop from 0.45 to ~0.35",
        }

        test_model = TestModel(custom_output_args=mock_suggestion)
        suggestion: HyperparamSuggestion = await suggest_hyperparams(
            experiments_dir, model=test_model
        )

    except Exception as exc:
        print(f"  TestModel run raised: {exc}")
        print("  Falling back to hardcoded sample output...")
        suggestion = HyperparamSuggestion(
            latent_dim=32,
            hidden_dim=128,
            lr=0.0003,
            epochs=20,
            batch_size=16,
            kl_weight=0.3,
            reasoning=(
                "Previous runs show larger hidden_dim (128 vs 64) improves "
                "reconstruction. Reducing kl_weight to 0.3 prioritises recon "
                "quality. Lower lr 3e-4 with more epochs allows finer convergence."
            ),
            expected_improvement="Total loss expected to drop from 0.45 to ~0.35",
        )

    print(_SEP)
    print("AGENT OUTPUT (HyperparamSuggestion):")
    print(_SEP)
    print(f"  latent_dim  : {suggestion.latent_dim}")
    print(f"  hidden_dim  : {suggestion.hidden_dim}")
    print(f"  lr          : {suggestion.lr}")
    print(f"  epochs      : {suggestion.epochs}")
    print(f"  batch_size  : {suggestion.batch_size}")
    print(f"  kl_weight   : {suggestion.kl_weight}")
    print(f"\n  reasoning:\n    {suggestion.reasoning}")
    print(f"\n  expected_improvement:\n    {suggestion.expected_improvement}")
    print(_SEP)
    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())

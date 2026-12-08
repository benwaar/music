"""Demo: RAG memory search — adds sample experiments and searches by query.

Creates 4 sample ExperimentLogs, embeds them via sentence-transformers,
then searches with a query string (default: "low learning rate high kl").

Usage:
    python -m prism.demo.search_memory
    python -m prism.demo.search_memory "high learning rate"
    python -m prism.demo.search_memory "small latent space good loss"
"""

from __future__ import annotations

import argparse
from datetime import datetime

from prism.agents.experiment_log import ExperimentLog
from prism.mcp.memory import ExperimentMemory, format_experiment_text
from prism.schemas.config import TrainingConfig
from prism.schemas.results import EvalMetrics, ExperimentResult

_SEP = "─" * 60

_SAMPLES: list[dict] = [
    {
        "experiment_id": "demo-alpha-0001",
        "latent_dim": 16, "hidden_dim": 64,
        "lr": 1e-3, "kl_weight": 1.0,
        "losses": [0.85, 0.72, 0.65, 0.60, 0.59],
        "notes": "baseline, high kl weight, standard lr",
        "provider": "ollama",
    },
    {
        "experiment_id": "demo-beta-0002",
        "latent_dim": 32, "hidden_dim": 128,
        "lr": 1e-4, "kl_weight": 0.1,
        "losses": [0.78, 0.60, 0.48, 0.41, 0.38, 0.36],
        "notes": "very low learning rate, low kl, good reconstruction",
        "provider": "claude",
    },
    {
        "experiment_id": "demo-gamma-0003",
        "latent_dim": 8, "hidden_dim": 32,
        "lr": 5e-3, "kl_weight": 2.0,
        "losses": [0.92, 0.85, 0.82, 0.81],
        "notes": "high learning rate overfit risk, high kl divergence",
        "provider": "ollama",
    },
    {
        "experiment_id": "demo-delta-0004",
        "latent_dim": 64, "hidden_dim": 256,
        "lr": 3e-4, "kl_weight": 0.5,
        "losses": [0.70, 0.52, 0.40, 0.33, 0.29, 0.27, 0.25],
        "notes": "large model, balanced kl, best loss so far",
        "provider": "claude",
    },
]


def _make_log(sample: dict) -> ExperimentLog:
    losses: list[float] = sample["losses"]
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
            latent_dim=sample["latent_dim"],
            hidden_dim=sample["hidden_dim"],
            lr=sample["lr"],
            epochs=len(losses),
            batch_size=16,
            kl_weight=sample["kl_weight"],
        ),
        metrics=metrics,
        best_epoch=best_epoch,
        timestamp=datetime.now(),
        notes=sample.get("notes", ""),
    )
    return ExperimentLog(
        experiment_id=sample["experiment_id"],
        run_duration_seconds=12.0,
        provider=sample.get("provider", "demo"),
        result=result,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo RAG memory search over experiments.")
    parser.add_argument(
        "query",
        nargs="?",
        default="low learning rate high kl",
        help="Search query string (default: 'low learning rate high kl')",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="Number of results to return (default: 2)",
    )
    args = parser.parse_args()

    print("=== Prism Memory Search Demo ===\n")

    # Build sample experiments
    logs = [_make_log(s) for s in _SAMPLES]

    print(f"Step 1: Building memory from {len(logs)} sample experiments")
    print("  (Sentence-transformer model loads on first use — may download once)")
    mem = ExperimentMemory()

    for log in logs:
        text = format_experiment_text(log)
        print(f"  + [{log.experiment_id[:12]}] {text[:70]}...")
        mem.add_to_memory(log)

    print(f"\n  Memory size: {len(mem._store)} embeddings\n")  # noqa: SLF001

    # Search
    print(_SEP)
    print(f"  QUERY: \"{args.query}\"  (top_k={args.top_k})")
    print(_SEP)

    results = mem.search(args.query, top_k=args.top_k)

    if not results:
        print("  No results returned.")
        return

    print(f"  Found {len(results)} result(s):\n")
    for rank, log in enumerate(results, start=1):
        cfg = log.result.config
        best_m = next(
            (m for m in log.result.metrics if m.epoch == log.result.best_epoch),
            log.result.metrics[-1],
        )
        print(f"  #{rank}  id={log.experiment_id}")
        print(f"       provider={log.provider}")
        print(
            f"       latent_dim={cfg.latent_dim}  hidden_dim={cfg.hidden_dim}"
            f"  lr={cfg.lr}  kl_weight={cfg.kl_weight}"
        )
        print(f"       best_loss={best_m.total_loss:.4f} at epoch {log.result.best_epoch}")
        if log.result.notes:
            print(f"       notes: {log.result.notes}")
        print()

    print(_SEP)
    print("Done.")


if __name__ == "__main__":
    main()

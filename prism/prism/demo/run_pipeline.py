"""Demo: Strands pipeline tools — runs each tool directly, no LLM needed.

Calls the five @tool functions in prism/strands/tools.py with minimal configs.
Training uses a tiny model (latent_dim=8, hidden_dim=32, epochs=2) for speed.

Usage:
    python -m prism.demo.run_pipeline
"""

from __future__ import annotations

from pathlib import Path

_SEP = "─" * 60

# Data directory: prefer tests/fixtures, fall back to _data/melodies/imported
_REPO_ROOT = Path(__file__).parent.parent.parent
_DATA_DIR = _REPO_ROOT / "tests" / "fixtures"
if not _DATA_DIR.exists() or not any(_DATA_DIR.glob("*.json")):
    _DATA_DIR = _REPO_ROOT / "_data" / "melodies" / "imported"


def _header(title: str) -> None:
    print(f"\n{_SEP}")
    print(f"  {title}")
    print(_SEP)


def main() -> None:
    print("=== Prism Pipeline Demo ===")
    print(f"Data dir: {_DATA_DIR}")

    # Import after path check so errors are readable
    from prism.strands.tools import (  # noqa: PLC0415
        cross_modal_map,
        evaluate_model,
        load_corpus,
        suggest_next_experiment,
        train_model,
    )

    # ------------------------------------------------------------------ #
    # Step 1: load corpus
    # ------------------------------------------------------------------ #
    _header("Step 1: Loading corpus")
    corpus_result = load_corpus(str(_DATA_DIR))
    if "error" in corpus_result:
        print(f"  ERROR: {corpus_result['error']}")
        print("  Cannot continue without corpus — check data dir.")
        return
    print(f"  Loaded {corpus_result['count']} melodies from {corpus_result['data_dir']}")

    # ------------------------------------------------------------------ #
    # Step 2: train VAE (tiny config for speed)
    # ------------------------------------------------------------------ #
    _header("Step 2: Training VAE (latent_dim=8, hidden_dim=32, epochs=2)")
    train_result = train_model(
        latent_dim=8,
        hidden_dim=32,
        lr=1e-3,
        epochs=2,
        batch_size=8,
        kl_weight=0.5,
        data_dir=str(_DATA_DIR),
    )
    if "error" in train_result:
        print(f"  ERROR: {train_result['error']}")
        return

    print(f"  Best epoch : {train_result['best_epoch']}")
    print(f"  Best loss  : {train_result['best_loss']}")
    print("  Epoch-by-epoch metrics:")
    for m in train_result["metrics_summary"]:
        print(
            f"    epoch {m['epoch']:>2}  total={m['total_loss']:.5f}"
            f"  recon={m['recon_loss']:.5f}  kl={m['kl_loss']:.5f}"
        )

    # ------------------------------------------------------------------ #
    # Step 3: evaluate
    # ------------------------------------------------------------------ #
    _header("Step 3: Evaluating results")
    eval_result = evaluate_model(
        best_epoch=train_result["best_epoch"],
        best_loss=train_result["best_loss"],
        recon_loss=train_result["metrics_summary"][train_result["best_epoch"]]["recon_loss"],
        kl_loss=train_result["metrics_summary"][train_result["best_epoch"]]["kl_loss"],
    )
    print(f"  Quality     : {eval_result['quality']}")
    print(f"  KL fraction : {eval_result['kl_fraction']:.1%}")
    print(f"  Summary     : {eval_result['summary']}")

    # ------------------------------------------------------------------ #
    # Step 4: cross-modal mapping
    # ------------------------------------------------------------------ #
    _header("Step 4: Cross-modal mapping (visual → audio character)")
    visual_params = [
        {"label": "warm vivid",   "hue": 0.05, "saturation": 0.9, "brightness": 0.8, "motion": 0.7, "texture": 0.4},
        {"label": "cool muted",   "hue": 0.6,  "saturation": 0.2, "brightness": 0.4, "motion": 0.2, "texture": 0.6},
        {"label": "violet rough", "hue": 0.75, "saturation": 0.8, "brightness": 0.6, "motion": 0.5, "texture": 0.9},
    ]
    for vp in visual_params:
        label = vp.pop("label")
        result = cross_modal_map(**vp)  # type: ignore[arg-type]
        print(f"  [{label}] → {result['description']}")

    # ------------------------------------------------------------------ #
    # Step 5: suggest next experiment (empty dir → baseline suggestion)
    # ------------------------------------------------------------------ #
    _header("Step 5: Suggest next experiment (no history)")
    import tempfile  # noqa: PLC0415
    with tempfile.TemporaryDirectory(prefix="prism_demo_") as tmp_dir:
        suggest_result = suggest_next_experiment(tmp_dir)
    print(f"  {suggest_result.get('suggestion_context', suggest_result)}")

    print(f"\n{_SEP}")
    print("Done.")


if __name__ == "__main__":
    main()

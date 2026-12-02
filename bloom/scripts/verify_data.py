#!/usr/bin/env python3
"""
Verify the spectrogram dataset — print stats per chip type and plot examples.

Loads .npy spectrograms from _data/spectrograms/{sid,mod}/ and prints:
  - file count
  - spectrogram shape
  - value range (min, max, mean)
Saves example spectrogram plots to _data/plots/.

Usage:
    python scripts/verify_data.py
    python scripts/verify_data.py --data _data/spectrograms --plots _data/plots
    python scripts/verify_data.py --types sid
    python scripts/verify_data.py --n-examples 4
    python scripts/verify_data.py --no-plots
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CHIP_TYPES: list[str] = ["sid", "mod"]


# ── stats ─────────────────────────────────────────────────────────────────────

def load_spectrograms(spec_dir: Path) -> list[np.ndarray]:
    """Load all .npy files from spec_dir. Returns empty list if dir missing."""
    if not spec_dir.exists():
        return []
    paths = sorted(spec_dir.glob("*.npy"))
    return [np.load(str(p)) for p in paths]


def compute_stats(specs: list[np.ndarray]) -> dict[str, object]:
    """Return count, shape, min, max, mean for a list of arrays."""
    if not specs:
        return {"count": 0, "shape": None, "min": None, "max": None, "mean": None}
    stacked = np.stack(specs)
    return {
        "count": len(specs),
        "shape": specs[0].shape,
        "min": float(stacked.min()),
        "max": float(stacked.max()),
        "mean": float(stacked.mean()),
    }


def print_stats(chip_type: str, stats: dict[str, object]) -> None:
    """Print stats for one chip type."""
    print(f"\n--- {chip_type.upper()} ---")
    if stats["count"] == 0:
        print("  No spectrograms found.")
        return
    print(f"  Count : {stats['count']}")
    print(f"  Shape : {stats['shape']}")
    print(f"  Min   : {stats['min']:.4f}")
    print(f"  Max   : {stats['max']:.4f}")
    print(f"  Mean  : {stats['mean']:.4f}")


# ── plots ─────────────────────────────────────────────────────────────────────

def plot_examples(
    chip_type: str,
    specs: list[np.ndarray],
    plots_dir: Path,
    n_examples: int,
) -> None:
    """Save example spectrogram plots as PNG. Skips if matplotlib unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"  matplotlib not available — skipping plots for {chip_type}")
        return

    if not specs:
        print(f"  No data for {chip_type} — skipping plots")
        return

    plots_dir.mkdir(parents=True, exist_ok=True)
    n = min(n_examples, len(specs))

    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.imshow(specs[i], origin="lower", aspect="auto", cmap="magma")
        ax.set_title(f"{chip_type} #{i}")
        ax.set_xlabel("Time frames")
        ax.set_ylabel("Mel bins")
        fig.colorbar(ax.images[0], ax=ax, label="Norm. log-mel")

    fig.suptitle(f"{chip_type.upper()} — example spectrograms")
    fig.tight_layout()
    out_path = plots_dir / f"{chip_type}_examples.png"
    fig.savefig(str(out_path), dpi=100)
    plt.close(fig)
    print(f"  Plots saved: {out_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify spectrogram dataset — stats and example plots."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("_data/spectrograms"),
        help="Spectrogram root directory (default: _data/spectrograms)",
    )
    parser.add_argument(
        "--plots",
        type=Path,
        default=Path("_data/plots"),
        help="Output directory for plots (default: _data/plots)",
    )
    parser.add_argument(
        "--types",
        nargs="+",
        default=CHIP_TYPES,
        choices=CHIP_TYPES,
        help="Chip types to check (default: all)",
    )
    parser.add_argument(
        "--n-examples",
        type=int,
        default=3,
        help="Number of example spectrograms to plot per chip type (default: 3)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip saving plots",
    )
    args = parser.parse_args()

    print(f"Data root: {args.data}")
    total = 0

    for chip_type in args.types:
        specs = load_spectrograms(args.data / chip_type)
        stats = compute_stats(specs)
        print_stats(chip_type, stats)
        count_val = stats["count"]
        total += count_val if isinstance(count_val, int) else 0

        if not args.no_plots:
            plot_examples(chip_type, specs, args.plots, args.n_examples)

    print(f"\nTotal spectrograms: {total}")


if __name__ == "__main__":
    main()

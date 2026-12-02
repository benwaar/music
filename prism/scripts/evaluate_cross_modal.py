"""Cross-modal evaluation and visualisation: melody → visual parameters.

Usage:
    python scripts/evaluate_cross_modal.py

Outputs (to _data/plots/):
    cross_modal_mood_vs_hue.png       — mood category vs predicted hue
    cross_modal_energy_vs_saturation.png — energy category vs predicted saturation
    cross_modal_swatches.png          — colour swatches for sampled melodies

Outputs (to _data/reports/):
    cross_modal_eval.json             — per-param correlations, samples, assessment
"""

import json
import sys
from colorsys import hsv_to_rgb
from datetime import datetime
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import numpy.typing as npt
import torch

# Allow running from project root without installing
sys.path.insert(0, str(Path(__file__).parent.parent))

from prism.data.encoder import encode_notes, pad_or_truncate
from prism.data.loader import load_melodies
from prism.models.cross_modal import CrossModalHead, derive_visual_targets, visual_params_to_tensor
from prism.models.vae import MelodyVAE
from prism.schemas.config import TrainingConfig
from prism.schemas.melody import Melody
from prism.schemas.visual import CrossModalConfig, VisualParams

_DATA_DIR = Path("_data/melodies/imported")
_CHECKPOINT_DIR = Path("_data/checkpoints")
_REPORTS_DIR = Path("_data/reports")
_PLOTS_DIR = Path("_data/plots")

_VAE_CHECKPOINT = _CHECKPOINT_DIR / "vae_latest.pt"
_CROSS_MODAL_CHECKPOINT = _CHECKPOINT_DIR / "cross_modal_latest.pt"

_INPUT_DIM = 2
_MAX_SEQ_LEN = 128

# Colour scheme consistent with the latent visualisation plots
_STYLE = {
    "figure_bg": "#1a1a2e",
    "axes_bg": "#16213e",
    "text": "#e0e0e0",
    "grid": "#2a2a4a",
    "accent": "#0f3460",
}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def _load_vae(latent_dim: int) -> MelodyVAE:
    if not _VAE_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"VAE checkpoint not found: {_VAE_CHECKPOINT}\n"
            "Run scripts/train_vae.py first."
        )
    cfg = TrainingConfig(latent_dim=latent_dim, hidden_dim=128)
    vae = MelodyVAE(input_dim=_INPUT_DIM, seq_len=_MAX_SEQ_LEN, config=cfg)
    vae.load_state_dict(torch.load(_VAE_CHECKPOINT, weights_only=True, map_location="cpu"))
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False
    return vae


def _load_cross_modal_head(config: CrossModalConfig) -> CrossModalHead:
    if not _CROSS_MODAL_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Cross-modal checkpoint not found: {_CROSS_MODAL_CHECKPOINT}\n"
            "Run scripts/train_cross_modal.py first."
        )
    head = CrossModalHead(config)
    head.load_state_dict(torch.load(_CROSS_MODAL_CHECKPOINT, weights_only=True, map_location="cpu"))
    head.eval()
    return head


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------


def _encode_to_latent(melodies: list[Melody], vae: MelodyVAE) -> torch.Tensor:
    """Encode all melodies to mu vectors — (N, latent_dim)."""
    tensors = [pad_or_truncate(encode_notes(m), _MAX_SEQ_LEN) for m in melodies]
    batch = torch.stack(tensors)
    with torch.no_grad():
        mu, _ = vae.encoder(batch)
    return cast(torch.Tensor, mu)


def _predict_visual(latent: torch.Tensor, head: CrossModalHead) -> torch.Tensor:
    """Run cross-modal head on (N, latent_dim) → (N, 5) visual params."""
    with torch.no_grad():
        return cast(torch.Tensor, head(latent))


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------


def _pearson_r(a: npt.NDArray[np.float32], b: npt.NDArray[np.float32]) -> float:
    """Return Pearson r between two 1-D arrays; NaN → 0.0."""
    if len(a) < 2:
        return 0.0
    corr = np.corrcoef(a, b)
    val = float(corr[0, 1])
    return 0.0 if np.isnan(val) else val


def _r2(a: npt.NDArray[np.float32], b: npt.NDArray[np.float32]) -> float:
    """R² = Pearson r²."""
    return _pearson_r(a, b) ** 2


def _compute_correlations(
    predicted: npt.NDArray[np.float32],
    targets: npt.NDArray[np.float32],
) -> dict[str, dict[str, float]]:
    """Return per-param {pearson_r, r2} dicts.

    Column order: [hue, saturation, brightness, motion, texture].
    """
    param_names = ["hue", "saturation", "brightness", "motion", "texture"]
    result: dict[str, dict[str, float]] = {}
    for i, name in enumerate(param_names):
        pred_col = predicted[:, i]
        target_col = targets[:, i]
        r = _pearson_r(pred_col, target_col)
        result[name] = {"pearson_r": round(r, 4), "r2": round(r ** 2, 4)}
    return result


# ---------------------------------------------------------------------------
# Plot helpers — shared style
# ---------------------------------------------------------------------------


def _apply_dark_style(fig: plt.Figure, ax: plt.Axes) -> None:  # type: ignore[name-defined]
    fig.patch.set_facecolor(_STYLE["figure_bg"])
    ax.set_facecolor(_STYLE["axes_bg"])
    ax.tick_params(colors=_STYLE["text"])
    ax.xaxis.label.set_color(_STYLE["text"])
    ax.yaxis.label.set_color(_STYLE["text"])
    ax.title.set_color(_STYLE["text"])
    for spine in ax.spines.values():
        spine.set_edgecolor(_STYLE["grid"])
    ax.grid(True, color=_STYLE["grid"], linewidth=0.5, alpha=0.6)


# ---------------------------------------------------------------------------
# Plot 1: Mood vs Predicted Hue
# ---------------------------------------------------------------------------


def _plot_mood_vs_hue(
    melodies: list[Melody],
    predicted: npt.NDArray[np.float32],
    out_path: Path,
) -> None:
    """Scatter: mood category (x) vs predicted hue (y)."""
    mood_vals: list[float] = []
    hue_vals: list[float] = []
    mood_map = {"bright": 0.0, "melancholic": 1.0}

    for i, m in enumerate(melodies):
        raw = (m.analysis.mood or "").strip().lower()
        if raw in mood_map:
            mood_vals.append(mood_map[raw])
            hue_vals.append(float(predicted[i, 0]))

    if not mood_vals:
        print("  [warn] No mood labels found — skipping mood vs hue plot")
        return

    x = np.array(mood_vals)
    y = np.array(hue_vals)

    # Colour each point by its own predicted hue (HSV → RGB)
    point_colours = [
        hsv_to_rgb(h / 360.0, 0.8, 0.9) for h in y
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x + np.random.uniform(-0.05, 0.05, len(x)), y, c=point_colours, s=40, alpha=0.8, edgecolors="none")
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["bright", "melancholic"])
    ax.set_xlabel("Mood (discrete label)")
    ax.set_ylabel("Predicted hue (°)")
    ax.set_title("Mood → Predicted Hue\nWarm (0–90°) expected for bright; cool (180–270°) for melancholic")
    _apply_dark_style(fig, ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 2: Energy vs Predicted Saturation
# ---------------------------------------------------------------------------


def _plot_energy_vs_saturation(
    melodies: list[Melody],
    predicted: npt.NDArray[np.float32],
    out_path: Path,
) -> None:
    """Scatter: energy category (x) vs predicted saturation (y)."""
    energy_vals: list[float] = []
    sat_vals: list[float] = []
    energy_map = {"low": 0.0, "medium": 1.0, "high": 2.0}

    for i, m in enumerate(melodies):
        raw = (m.analysis.energy or "").strip().lower()
        if raw in energy_map:
            energy_vals.append(energy_map[raw])
            sat_vals.append(float(predicted[i, 1]))

    if not energy_vals:
        print("  [warn] No energy labels found — skipping energy vs saturation plot")
        return

    x = np.array(energy_vals)
    y = np.array(sat_vals)

    fig, ax = plt.subplots(figsize=(8, 5))
    scatter_colours = ["#4fc3f7", "#7c4dff", "#f06292"]  # low, medium, high
    for ev, label in [(0.0, "low"), (1.0, "medium"), (2.0, "high")]:
        mask = x == ev
        if mask.any():
            ax.scatter(
                x[mask] + np.random.uniform(-0.05, 0.05, mask.sum()),
                y[mask],
                c=scatter_colours[int(ev)],
                label=label,
                s=40,
                alpha=0.8,
                edgecolors="none",
            )

    ax.set_xticks([0.0, 1.0, 2.0])
    ax.set_xticklabels(["low", "medium", "high"])
    ax.set_xlabel("Energy (discrete label)")
    ax.set_ylabel("Predicted saturation (0–1)")
    ax.set_title("Energy → Predicted Saturation\nHigh energy expected → higher saturation")
    legend = ax.legend(title="Energy", facecolor=_STYLE["axes_bg"], labelcolor=_STYLE["text"])
    legend.get_title().set_color(_STYLE["text"])
    _apply_dark_style(fig, ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 3: Colour swatches
# ---------------------------------------------------------------------------


def _hsb_to_rgb(hue: float, saturation: float, brightness: float) -> tuple[float, float, float]:
    """Convert HSB (HSV) to RGB — all inputs in correct range."""
    return hsv_to_rgb(hue / 360.0, saturation, brightness)


def _plot_swatches(
    melodies: list[Melody],
    predicted: npt.NDArray[np.float32],
    out_path: Path,
    n: int = 15,
) -> None:
    """Colour swatch grid for a sample of melodies."""
    # Sample evenly across the corpus
    total = len(melodies)
    indices = [int(i * total / n) for i in range(n)]

    fig, axes = plt.subplots(1, n, figsize=(n * 1.1 + 1, 4))
    fig.patch.set_facecolor(_STYLE["figure_bg"])

    for col, idx in enumerate(indices):
        m = melodies[idx]
        p = predicted[idx]
        hue, sat, bri = float(p[0]), float(p[1]), float(p[2])
        rgb = _hsb_to_rgb(hue, sat, bri)

        ax = axes[col]
        ax.add_patch(mpatches.Rectangle((0, 0), 1, 1, color=rgb))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        # Truncate title for readability
        title = (m.title or f"#{idx}")[:12]
        ax.set_title(
            title,
            fontsize=6,
            color=_STYLE["text"],
            rotation=45,
            ha="right",
            pad=4,
        )
        # Hue/sat/bri label below
        ax.text(
            0.5, -0.08,
            f"H{hue:.0f}\nS{sat:.2f}\nB{bri:.2f}",
            ha="center",
            va="top",
            fontsize=5,
            color=_STYLE["text"],
            transform=ax.transAxes,
        )

    fig.suptitle("Predicted Colour Swatches — Sampled Melodies", color=_STYLE["text"], fontsize=10, y=1.05)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 1.0))
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Assessment
# ---------------------------------------------------------------------------


def _assess_mapping(
    melodies: list[Melody],
    predicted: npt.NDArray[np.float32],
    correlations: dict[str, dict[str, float]],
) -> str:
    """Produce a short qualitative assessment text for the eval report."""
    hue_r = correlations.get("hue", {}).get("pearson_r", 0.0)
    sat_r = correlations.get("saturation", {}).get("pearson_r", 0.0)

    hue_ok = abs(hue_r) > 0.3
    sat_ok = abs(sat_r) > 0.3

    # Check a bright melody example
    bright_hues: list[float] = []
    melancholic_hues: list[float] = []
    for i, m in enumerate(melodies):
        mood = (m.analysis.mood or "").lower()
        h = float(predicted[i, 0])
        if mood == "bright":
            bright_hues.append(h)
        elif mood == "melancholic":
            melancholic_hues.append(h)

    hue_direction_ok = False
    if bright_hues and melancholic_hues:
        hue_direction_ok = np.mean(bright_hues) < np.mean(melancholic_hues)

    lines = [
        f"Hue correlation with mood proxy: pearson_r={hue_r:.3f} ({'OK' if hue_ok else 'WEAK'})",
        f"Saturation correlation with energy proxy: pearson_r={sat_r:.3f} ({'OK' if sat_ok else 'WEAK'})",
    ]
    if bright_hues and melancholic_hues:
        lines.append(
            f"Bright melodies → mean hue {np.mean(bright_hues):.1f}°; "
            f"melancholic → {np.mean(melancholic_hues):.1f}° "
            f"(direction {'correct — warm < cool' if hue_direction_ok else 'REVERSED — unexpected'})"
        )

    if hue_ok and sat_ok and hue_direction_ok:
        verdict = "PASS — mapping shows meaningful correlation across hue and saturation."
    elif hue_ok or sat_ok:
        verdict = "PARTIAL — some parameters correlate; mapping is learning but noisy."
    else:
        verdict = "WEAK — correlations are low; consider more epochs or better proxy targets."

    lines.append(f"Overall verdict: {verdict}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    _PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    config = CrossModalConfig(
        hidden_dims=[64, 32],
        learning_rate=1e-3,
        epochs=100,
        latent_dim=32,
        visual_dim=5,
    )

    # --- Load data ---
    print(f"Loading melodies from {_DATA_DIR} ...")
    melodies = load_melodies(_DATA_DIR)
    if not melodies:
        raise ValueError(f"No valid melodies found in {_DATA_DIR}")
    print(f"  Loaded {len(melodies)} melodies")

    # --- Load models ---
    print(f"Loading VAE from {_VAE_CHECKPOINT} ...")
    vae = _load_vae(latent_dim=config.latent_dim)
    print("  VAE loaded and frozen")

    print(f"Loading cross-modal head from {_CROSS_MODAL_CHECKPOINT} ...")
    head = _load_cross_modal_head(config)
    print("  CrossModalHead loaded")

    # --- Encode → predict ---
    print("Encoding melodies to latent vectors ...")
    latent = _encode_to_latent(melodies, vae)
    print(f"  Latent shape: {latent.shape}")

    print("Predicting visual parameters ...")
    predicted_tensor = _predict_visual(latent, head)
    predicted = predicted_tensor.numpy()
    print(f"  Predictions shape: {predicted.shape}")

    # --- Derive proxy targets for correlation ---
    print("Deriving proxy targets ...")
    proxy_list = derive_visual_targets(melodies)
    proxy_tensor = visual_params_to_tensor(proxy_list)
    proxy = proxy_tensor.numpy()

    # --- Correlations ---
    print("\nComputing correlations (predicted vs proxy targets) ...")
    correlations = _compute_correlations(predicted, proxy)
    for name, vals in correlations.items():
        print(f"  {name:12s}  r={vals['pearson_r']:+.4f}  R²={vals['r2']:.4f}")

    # --- Assessment ---
    assessment = _assess_mapping(melodies, predicted, correlations)
    print(f"\nAssessment:\n{assessment}")

    # --- Plots ---
    print("\nGenerating plots ...")
    _plot_mood_vs_hue(
        melodies, predicted,
        _PLOTS_DIR / "cross_modal_mood_vs_hue.png",
    )
    _plot_energy_vs_saturation(
        melodies, predicted,
        _PLOTS_DIR / "cross_modal_energy_vs_saturation.png",
    )
    _plot_swatches(
        melodies, predicted,
        _PLOTS_DIR / "cross_modal_swatches.png",
        n=min(15, len(melodies)),
    )

    # --- Sample predictions for the report ---
    sample_n = min(20, len(melodies))
    sample_step = max(1, len(melodies) // sample_n)
    sample_predictions: dict[str, dict[str, float | str]] = {}
    for i in range(0, len(melodies), sample_step):
        if len(sample_predictions) >= sample_n:
            break
        m = melodies[i]
        p = predicted[i]
        key = m.title or f"melody_{i}"
        sample_predictions[key] = {
            "hue": round(float(p[0]), 2),
            "saturation": round(float(p[1]), 4),
            "brightness": round(float(p[2]), 4),
            "motion": round(float(p[3]), 4),
            "texture": round(float(p[4]), 4),
            "mood": m.analysis.mood or "",
            "energy": m.analysis.energy or "",
        }

    # --- Save eval report ---
    report = {
        "timestamp": datetime.now().isoformat(),
        "config": config.model_dump(),
        "corpus": {"num_melodies": len(melodies)},
        "correlations": correlations,
        "assessment": assessment,
        "sample_predictions": sample_predictions,
        "plots": [
            str(_PLOTS_DIR / "cross_modal_mood_vs_hue.png"),
            str(_PLOTS_DIR / "cross_modal_energy_vs_saturation.png"),
            str(_PLOTS_DIR / "cross_modal_swatches.png"),
        ],
    }
    report_path = _REPORTS_DIR / "cross_modal_eval.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\nReport saved: {report_path}")
    print("Done.")


if __name__ == "__main__":
    main()

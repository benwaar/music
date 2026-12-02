"""Prism demo — melody in, visual parameters out.

Runs a handful of melodies through the full pipeline:
  melody JSON → VAE encoder → 32-dim latent → CrossModalHead → visual params

Prints a table and renders colour swatches to _data/plots/demo_swatches.png.

Usage:
    ./run.sh python scripts/demo.py
"""

import sys
from colorsys import hsv_to_rgb
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from prism.data.encoder import encode_notes, pad_or_truncate
from prism.data.loader import load_melodies
from prism.models.cross_modal import CrossModalHead, derive_visual_targets
from prism.models.vae import MelodyVAE
from prism.schemas.config import TrainingConfig
from prism.schemas.melody import Melody
from prism.schemas.visual import CrossModalConfig

_DATA_DIR = Path("_data/melodies/imported")
_VAE_CKPT = Path("_data/checkpoints/vae_latest.pt")
_CM_CKPT = Path("_data/checkpoints/cross_modal_latest.pt")
_OUT = Path("_data/plots/demo_swatches.png")

_INPUT_DIM = 2
_MAX_SEQ_LEN = 128

# Pick melodies by partial title match — recognisable songs
_PICKS = [
    "ABBA",
    "Depeche_Mode",
    "Nirvana",
    "Beethoven",
    "Bach",
    "Queen",
    "Radiohead",
    "Bob_Marley",
    "Chopin",
    "Daft_Punk",
    "10cc",
    "311",
]

_STYLE = {
    "bg": "#1a1a2e",
    "axes": "#16213e",
    "text": "#e0e0e0",
    "grid": "#2a2a4a",
    "dim": "#888888",
}


def pick_melodies(all_melodies: list[Melody], picks: list[str]) -> list[Melody]:
    """Select one melody per pick substring (first match)."""
    selected: list[Melody] = []
    used: set[str] = set()
    for pick in picks:
        for m in all_melodies:
            key = m.title.replace(" ", "_").replace("/", "_")
            if pick.lower() in key.lower() and m.title not in used:
                selected.append(m)
                used.add(m.title)
                break
    return selected


def main() -> None:
    # Load models
    config = CrossModalConfig(hidden_dims=[64, 32], latent_dim=32, visual_dim=5)
    vae_cfg = TrainingConfig(latent_dim=32, hidden_dim=128)

    vae = MelodyVAE(input_dim=_INPUT_DIM, seq_len=_MAX_SEQ_LEN, config=vae_cfg)
    vae.load_state_dict(torch.load(_VAE_CKPT, weights_only=True, map_location="cpu"))
    vae.eval()

    head = CrossModalHead(config)
    head.load_state_dict(torch.load(_CM_CKPT, weights_only=True, map_location="cpu"))
    head.eval()

    # Load and pick melodies
    all_melodies = load_melodies(_DATA_DIR)
    melodies = pick_melodies(all_melodies, _PICKS)

    if not melodies:
        print("No matching melodies found.")
        return

    # Encode → predict
    tensors = [pad_or_truncate(encode_notes(m), _MAX_SEQ_LEN) for m in melodies]
    batch = torch.stack(tensors)
    with torch.no_grad():
        mu, _ = vae.encoder(batch)
        preds = head(mu).numpy()

    # Also get proxy targets for comparison
    targets = derive_visual_targets(melodies)

    # Print table
    print()
    print(f"{'Melody':<40} {'Mood':<14} {'Energy':<8} {'Hue':>5} {'Sat':>5} {'Bri':>5} {'Mot':>5} {'Tex':>5}")
    print("─" * 100)
    for i, m in enumerate(melodies):
        p = preds[i]
        mood = (m.analysis.mood or "?")[:12]
        energy = (m.analysis.energy or "?")[:6]
        title = m.title[:38]
        print(f"{title:<40} {mood:<14} {energy:<8} {p[0]:5.1f} {p[1]:5.3f} {p[2]:5.3f} {p[3]:5.3f} {p[4]:5.3f}")

    # Render swatches
    n = len(melodies)
    fig, axes = plt.subplots(2, n, figsize=(n * 1.4 + 1, 5), gridspec_kw={"height_ratios": [3, 1]})
    fig.patch.set_facecolor(_STYLE["bg"])

    for col in range(n):
        m = melodies[col]
        p = preds[col]
        t = targets[col]
        hue, sat, bri = float(p[0]), float(p[1]), float(p[2])
        t_hue, t_sat, t_bri = t.hue, t.saturation, t.brightness

        # Top row: predicted colour
        ax = axes[0][col]
        rgb = hsv_to_rgb(hue / 360.0, sat, bri)
        ax.add_patch(mpatches.Rectangle((0, 0), 1, 1, color=rgb))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        title = m.title.split("/")[-1].strip()[:14]
        mood = (m.analysis.mood or "?")[:10]
        ax.set_title(f"{title}\n({mood})", fontsize=7, color=_STYLE["text"], pad=4)
        ax.text(0.5, -0.06, f"H{hue:.0f} S{sat:.2f} B{bri:.2f}", ha="center", va="top",
                fontsize=5, color=_STYLE["dim"], transform=ax.transAxes)

        # Bottom row: proxy target colour
        ax2 = axes[1][col]
        rgb_t = hsv_to_rgb(t_hue / 360.0, t_sat, t_bri)
        ax2.add_patch(mpatches.Rectangle((0, 0), 1, 1, color=rgb_t))
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.axis("off")

    # Row labels
    axes[0][0].text(-0.3, 0.5, "predicted", ha="right", va="center", fontsize=8,
                     color=_STYLE["text"], transform=axes[0][0].transAxes)
    axes[1][0].text(-0.3, 0.5, "target", ha="right", va="center", fontsize=8,
                     color=_STYLE["dim"], transform=axes[1][0].transAxes)

    fig.suptitle("Prism — Melody → Visual Parameters", color=_STYLE["text"], fontsize=12, y=1.02)
    _OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(_OUT, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nSwatch plot saved: {_OUT}")


if __name__ == "__main__":
    main()

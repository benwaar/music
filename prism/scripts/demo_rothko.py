"""Prism Rothko — melody in, Rothko-style colour field painting out.

Each melody becomes stacked colour bands:
  - Hue + saturation + brightness → dominant band colour
  - Motion → band count and proportion (high = more bands, uneven)
  - Texture → edge softness (smooth = blended, rough = hard edges)

Usage:
    ./run.sh python scripts/demo_rothko.py
"""

import sys
from colorsys import hsv_to_rgb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from prism.data.encoder import encode_notes, pad_or_truncate
from prism.data.loader import load_melodies
from prism.models.cross_modal import CrossModalHead
from prism.models.vae import MelodyVAE
from prism.schemas.config import TrainingConfig
from prism.schemas.melody import Melody
from prism.schemas.visual import CrossModalConfig

_DATA_DIR = Path("_data/melodies/imported")
_VAE_CKPT = Path("_data/checkpoints/vae_latest.pt")
_CM_CKPT = Path("_data/checkpoints/cross_modal_latest.pt")
_OUT = Path("_data/plots/demo_rothko.png")

_INPUT_DIM = 2
_MAX_SEQ_LEN = 128

_PICKS = [
    "ABBA",
    "Depeche_Mode",
    "Nirvana",
    "Beethoven",
    "Bach",
    "Chopin",
    "10cc",
    "311",
]

_BG = "#1a1a2e"
_TEXT = "#e0e0e0"
_DIM = "#888888"


def _hue_shift(base_hue: float, offset: float) -> float:
    """Shift hue by offset degrees, wrapping around 360."""
    return (base_hue + offset) % 360.0


def _vary_brightness(base: float, factor: float) -> float:
    """Adjust brightness, clamped to [0.05, 1.0]."""
    return max(0.05, min(1.0, base * factor))


def _band_proportions(motion: float, n_bands: int) -> list[float]:
    """Generate band height proportions from motion value.

    High motion → uneven dramatic splits. Low motion → balanced.
    """
    if n_bands == 1:
        return [1.0]

    # Start with equal proportions, then skew by motion
    props = np.ones(n_bands)

    # Golden ratio-ish split scaled by motion
    rng = np.random.RandomState(int(motion * 10000))
    noise = rng.exponential(scale=0.3 + motion * 1.5, size=n_bands)
    props = props + noise * motion

    # Ensure the dominant band is clearly largest
    props[0] *= 1.0 + motion * 2.0

    total = props.sum()
    return (props / total).tolist()


def _band_colours(
    hue: float, saturation: float, brightness: float, n_bands: int,
) -> list[tuple[float, float, float]]:
    """Generate n related colours from the base visual params.

    Dominant band uses the base colour. Secondary bands are hue-shifted
    with varied brightness — like a real Rothko where bands are related
    but distinct.
    """
    colours = []

    # Dominant band: base colour
    colours.append(hsv_to_rgb(hue / 360.0, saturation, brightness))

    # Secondary bands: shifted hue, varied brightness
    shifts = [30, -20, 45, -35, 60]
    bri_factors = [0.7, 1.2, 0.5, 0.85, 0.6]

    for i in range(1, n_bands):
        idx = (i - 1) % len(shifts)
        h = _hue_shift(hue, shifts[idx])
        b = _vary_brightness(brightness, bri_factors[idx])
        s = max(0.1, min(1.0, saturation * (0.8 + 0.4 * ((i % 2) == 0))))
        colours.append(hsv_to_rgb(h / 360.0, s, b))

    return colours


def _n_bands(motion: float) -> int:
    """Motion → number of bands. Low=2, mid=3, high=4-5."""
    if motion < 0.35:
        return 2
    if motion < 0.55:
        return 3
    if motion < 0.75:
        return 4
    return 5


def _edge_sigma(texture: float, band_height_px: float) -> float:
    """Texture → gaussian blur sigma for band edges.

    Low texture (smooth/legato) → soft blended edges.
    High texture (rough/staccato) → hard crisp edges.
    """
    # sigma as fraction of band height: smooth=15%, rough=1%
    frac = 0.15 - texture * 0.14
    return max(1.0, frac * band_height_px)


def render_rothko(
    hue: float,
    saturation: float,
    brightness: float,
    motion: float,
    texture: float,
    width: int = 400,
    height: int = 560,
    margin: float = 0.06,
) -> np.ndarray:
    """Render a Rothko-style colour field painting as an RGB array."""
    canvas = np.zeros((height, width, 3), dtype=np.float64)

    # Fill background — dark desaturated version of dominant hue
    bg_rgb = hsv_to_rgb(hue / 360.0, saturation * 0.15, brightness * 0.2)
    canvas[:] = bg_rgb

    # Compute bands
    n = _n_bands(motion)
    proportions = _band_proportions(motion, n)
    colours = _band_colours(hue, saturation, brightness, n)

    # Paint area (inside margins)
    mx = int(width * margin)
    my = int(height * margin)
    paint_w = width - 2 * mx
    paint_h = height - 2 * my
    gap = int(paint_h * 0.02)  # small gap between bands

    # Calculate band positions
    total_gap = gap * (n - 1)
    available = paint_h - total_gap
    band_heights = [max(1, int(p * available)) for p in proportions]

    y = my
    for i, (bh, colour) in enumerate(zip(band_heights, colours)):
        if y + bh > height - my:
            bh = height - my - y
        if bh <= 0:
            break

        # Create band with soft edges based on texture
        sigma = _edge_sigma(texture, bh)

        for row in range(bh):
            # Vertical fade at top and bottom of band
            dist_from_edge = min(row, bh - 1 - row)
            alpha = 1.0
            if sigma > 0:
                alpha = min(1.0, dist_from_edge / sigma)
                alpha = alpha * alpha * (3 - 2 * alpha)  # smoothstep

            # Horizontal fade at left and right edges
            for col in range(paint_w):
                h_dist = min(col, paint_w - 1 - col)
                h_alpha = min(1.0, h_dist / max(1, sigma * 0.6))
                h_alpha = h_alpha * h_alpha * (3 - 2 * h_alpha)

                a = alpha * h_alpha
                px_y = y + row
                px_x = mx + col
                if 0 <= px_y < height and 0 <= px_x < width:
                    for c in range(3):
                        canvas[px_y, px_x, c] = (
                            canvas[px_y, px_x, c] * (1 - a) + colour[c] * a
                        )

        y += bh + gap

    return np.clip(canvas, 0, 1)


def pick_melodies(all_melodies: list[Melody], picks: list[str]) -> list[Melody]:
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
    config = CrossModalConfig(hidden_dims=[64, 32], latent_dim=32, visual_dim=5)
    vae_cfg = TrainingConfig(latent_dim=32, hidden_dim=128)

    vae = MelodyVAE(input_dim=_INPUT_DIM, seq_len=_MAX_SEQ_LEN, config=vae_cfg)
    vae.load_state_dict(torch.load(_VAE_CKPT, weights_only=True, map_location="cpu"))
    vae.eval()

    head = CrossModalHead(config)
    head.load_state_dict(torch.load(_CM_CKPT, weights_only=True, map_location="cpu"))
    head.eval()

    all_melodies = load_melodies(_DATA_DIR)
    melodies = pick_melodies(all_melodies, _PICKS)

    if not melodies:
        print("No matching melodies found.")
        return

    tensors = [pad_or_truncate(encode_notes(m), _MAX_SEQ_LEN) for m in melodies]
    batch = torch.stack(tensors)
    with torch.no_grad():
        mu, _ = vae.encoder(batch)
        preds = head(mu).numpy()

    # Contrast-stretch: map each param's predicted range → full visual range
    for col_idx in range(5):
        col_min = preds[:, col_idx].min()
        col_max = preds[:, col_idx].max()
        span = col_max - col_min
        if span > 1e-6:
            preds[:, col_idx] = (preds[:, col_idx] - col_min) / span

    # Scale normalised [0,1] to target ranges
    preds[:, 0] *= 360.0       # hue: full wheel
    # sat, bri, motion, texture already [0,1] — push to usable range
    preds[:, 1] = 0.3 + preds[:, 1] * 0.7   # saturation: 0.3–1.0
    preds[:, 2] = 0.25 + preds[:, 2] * 0.7  # brightness: 0.25–0.95
    preds[:, 3] = 0.15 + preds[:, 3] * 0.85 # motion: 0.15–1.0
    preds[:, 4] = 0.05 + preds[:, 4] * 0.9  # texture: 0.05–0.95

    # Render Rothkos
    n = len(melodies)
    fig, axes = plt.subplots(1, n, figsize=(n * 2.8, 7))
    fig.patch.set_facecolor(_BG)

    for col in range(n):
        m = melodies[col]
        p = preds[col]
        hue, sat, bri, motion, texture = (
            float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4]),
        )

        rothko = render_rothko(hue, sat, bri, motion, texture)

        ax = axes[col]
        ax.imshow(rothko, aspect="auto")
        ax.axis("off")

        title = m.title.split("/")[-1].strip()
        if len(title) > 18:
            title = title[:16] + "…"
        mood = (m.analysis.mood or "?")[:12]
        energy = (m.analysis.energy or "?")[:8]

        ax.set_title(
            f"{title}\n{mood} · {energy}",
            fontsize=8, color=_TEXT, pad=6,
        )
        ax.text(
            0.5, -0.03,
            f"H{hue:.0f} S{sat:.2f} B{bri:.2f} M{motion:.2f} T{texture:.2f}",
            ha="center", va="top", fontsize=5, color=_DIM,
            transform=ax.transAxes,
        )

    fig.suptitle(
        "Prism — Melody → Rothko",
        color=_TEXT, fontsize=14, y=1.0,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    _OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(_OUT, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved: {_OUT}")


if __name__ == "__main__":
    main()

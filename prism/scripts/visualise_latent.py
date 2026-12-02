"""Latent space visualisation: encode full corpus, produce t-SNE scatter plots.

Usage:
    python scripts/visualise_latent.py

Outputs (to _data/plots/):
    latent_by_mood.png       — bright(0) vs melancholic(1)
    latent_by_energy.png     — low(0) vs medium(1)
    latent_by_key.png        — tempo (bpm, continuous proxy — style/key absent in corpus)
    latent_by_movement.png   — moderate(0) / angular(1) / flowing(2)

Note on label vocab:
    The imported corpus uses simplified auto-labels (bright/melancholic, low/medium,
    moderate/angular/flowing) that do not match the full LABEL_VOCAB terms.
    Labels are mapped directly from the raw string values here.
    Style/key data is absent in this corpus, so latent_by_key uses tempo as a proxy.
"""

import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch

# Allow running from project root without installing
sys.path.insert(0, str(Path(__file__).parent.parent))

from prism.data.dataset import MelodyDataset
from prism.data.loader import load_melodies
from prism.models.vae import MelodyVAE
from prism.schemas.config import DataConfig, TrainingConfig
from prism.schemas.melody import Melody
from prism.viz.latent import encode_corpus, plot_latent_2d

_DATA_DIR = Path("_data/melodies/imported")
_CHECKPOINT = Path("_data/checkpoints/vae_latest.pt")
_PLOTS_DIR = Path("_data/plots")

# Must match train_vae.py
_INPUT_DIM = 2
_TRAINING_CONFIG = TrainingConfig(
    latent_dim=32,
    hidden_dim=128,
    lr=1e-3,
    epochs=50,
    batch_size=16,
    kl_weight=1.0,
)
_DATA_CONFIG = DataConfig(
    data_dir=_DATA_DIR,
    max_seq_len=128,
    train_ratio=0.9,
    seed=42,
)

# Direct string-to-int maps for the actual values in the imported corpus
_MOOD_MAP: dict[str, float] = {"bright": 0.0, "melancholic": 1.0}
_ENERGY_MAP: dict[str, float] = {"low": 0.0, "medium": 1.0, "high": 2.0}
_MOVEMENT_MAP: dict[str, float] = {"moderate": 0.0, "angular": 1.0, "flowing": 2.0}


def _str_label(val: str | None, mapping: dict[str, float]) -> float:
    """Map a raw string label to a float; -1.0 if absent or unknown."""
    if val is None:
        return -1.0
    return mapping.get(val.strip(), -1.0)


def _build_label_arrays(melodies: list[Melody]) -> dict[str, npt.NDArray[np.float32]]:
    """Build 1D float label arrays per dimension for t-SNE colouring.

    Uses raw string values from the corpus — not LABEL_VOCAB encoding — because
    the imported corpus uses simplified auto-labels that don't match the full vocab.
    Style/key data is absent, so tempo (bpm) is used as a continuous proxy.
    """
    mood_vals = np.array(
        [_str_label(m.analysis.mood, _MOOD_MAP) for m in melodies],
        dtype=np.float32,
    )
    energy_vals = np.array(
        [_str_label(m.analysis.energy, _ENERGY_MAP) for m in melodies],
        dtype=np.float32,
    )
    movement_vals = np.array(
        [_str_label(m.analysis.movement, _MOVEMENT_MAP) for m in melodies],
        dtype=np.float32,
    )
    # Tempo as key proxy — normalised to [0, 1] for consistent colour scale
    tempos = np.array([float(m.tempo) for m in melodies], dtype=np.float32)
    t_min, t_max = tempos.min(), tempos.max()
    key_vals = (tempos - t_min) / max(t_max - t_min, 1.0)

    return {
        "mood": mood_vals,
        "energy": energy_vals,
        "movement": movement_vals,
        "key": key_vals,
    }


def _assess_clustering(label_vals: npt.NDArray[np.float32], dim_name: str) -> None:
    """Print a simple cluster quality note (unique categories, coverage)."""
    known = label_vals[label_vals >= 0]
    if len(known) == 0:
        print(f"  {dim_name}: no labelled melodies")
        return
    unique = np.unique(known)
    coverage = 100.0 * len(known) / max(len(label_vals), 1)
    print(
        f"  {dim_name}: {len(unique)} distinct values, "
        f"{coverage:.0f}% melodies have label "
        f"(range [{known.min():.2f}–{known.max():.2f}])"
    )


def main() -> None:
    _PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    if not _CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {_CHECKPOINT}\n"
            "Run `python scripts/train_vae.py` first."
        )

    print(f"Loading melodies from {_DATA_DIR} ...")
    melodies = load_melodies(_DATA_DIR)
    if not melodies:
        raise ValueError(f"No valid melodies found in {_DATA_DIR}")
    print(f"  Loaded {len(melodies)} melodies")

    print("Building dataset ...")
    dataset = MelodyDataset(melodies, _DATA_CONFIG)

    print(f"Loading checkpoint: {_CHECKPOINT} ...")
    model = MelodyVAE(
        input_dim=_INPUT_DIM,
        seq_len=_DATA_CONFIG.max_seq_len,
        config=_TRAINING_CONFIG,
    )
    state = torch.load(_CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    print("  Model loaded.")

    print("Encoding corpus ...")
    embeddings = encode_corpus(model, dataset)
    print(f"  Embeddings shape: {embeddings.shape}")

    print("\nBuilding label arrays ...")
    labels = _build_label_arrays(melodies)
    for dim_name, vals in labels.items():
        _assess_clustering(vals, dim_name)

    plots: list[tuple[str, npt.NDArray[np.float32], str]] = [
        ("latent_by_mood.png", labels["mood"], "mood (0=bright, 1=melancholic)"),
        ("latent_by_energy.png", labels["energy"], "energy (0=low, 1=medium, 2=high)"),
        ("latent_by_key.png", labels["key"], "tempo proxy (normalised bpm — style/key absent)"),
        ("latent_by_movement.png", labels["movement"], "movement (0=moderate, 1=angular, 2=flowing)"),
    ]

    print("\nGenerating t-SNE plots ...")
    for filename, label_vals, dim_label in plots:
        out = _PLOTS_DIR / filename
        print(f"  Plotting {filename} ...")
        plot_latent_2d(embeddings, label_vals, dim_label, out)
        print(f"    Saved: {out}")

    print("\nDone. Plots in:", _PLOTS_DIR)
    print("\nCluster assessment:")
    print("  t-SNE projects 32-dim latent vectors to 2D.")
    print("  Colour = label category index (or key-mode value).")
    print("  Look for colour gradients or clusters in each plot.")
    print("  A uniform/random colour distribution = no learned structure for that dim.")
    print("  Gradients or islands = VAE has captured that semantic dimension.")


if __name__ == "__main__":
    main()

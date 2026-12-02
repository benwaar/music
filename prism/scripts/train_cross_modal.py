"""Cross-modal head training: VAE latent vectors → visual parameters.

Usage:
    python scripts/train_cross_modal.py

Outputs:
    _data/checkpoints/cross_modal_latest.pt  — model state dict
    _data/reports/cross_modal_training.json  — loss curves and config
"""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import cast

import torch
from torch.optim import Adam

# Allow running from project root without installing
sys.path.insert(0, str(Path(__file__).parent.parent))

from prism.data.encoder import encode_notes, pad_or_truncate
from prism.data.loader import load_melodies
from prism.models.cross_modal import CrossModalHead, derive_visual_targets, visual_params_to_tensor
from prism.models.vae import MelodyVAE
from prism.schemas.config import TrainingConfig
from prism.schemas.melody import Melody
from prism.schemas.visual import CrossModalConfig

_DATA_DIR = Path("_data/melodies/imported")
_CHECKPOINT_DIR = Path("_data/checkpoints")
_REPORTS_DIR = Path("_data/reports")
_VAE_CHECKPOINT = _CHECKPOINT_DIR / "vae_latest.pt"

_INPUT_DIM = 2  # (MIDI pitch normalised, beat duration) per timestep
_MAX_SEQ_LEN = 128


def encode_melodies_to_latent(
    melodies: list[Melody],
    vae: MelodyVAE,
    max_seq_len: int,
) -> torch.Tensor:
    """Encode all melodies to latent mu vectors using the frozen VAE encoder.

    Returns (N, latent_dim) tensor of mu values (deterministic, no sampling).
    """
    note_tensors = [
        pad_or_truncate(encode_notes(m), max_seq_len) for m in melodies
    ]
    # Stack into a single batch for efficiency
    batch = torch.stack(note_tensors)  # (N, seq_len, input_dim)

    vae.eval()
    with torch.no_grad():
        mu, _ = vae.encoder(batch)  # (N, latent_dim)
    return cast(torch.Tensor, mu)


def main() -> None:
    _CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    config = CrossModalConfig(
        hidden_dims=[64, 32],
        learning_rate=1e-3,
        epochs=100,
        latent_dim=32,
        visual_dim=5,
    )

    # --- Load melodies ---
    print(f"Loading melodies from {_DATA_DIR} ...")
    melodies = load_melodies(_DATA_DIR)
    if not melodies:
        raise ValueError(f"No valid melodies found in {_DATA_DIR}")
    print(f"  Loaded {len(melodies)} melodies")

    # --- Load frozen VAE encoder ---
    print(f"Loading VAE checkpoint from {_VAE_CHECKPOINT} ...")
    if not _VAE_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"VAE checkpoint not found at {_VAE_CHECKPOINT}. "
            "Run scripts/train_vae.py first."
        )
    vae_training_cfg = TrainingConfig(
        latent_dim=config.latent_dim,
        hidden_dim=128,
    )
    vae = MelodyVAE(input_dim=_INPUT_DIM, seq_len=_MAX_SEQ_LEN, config=vae_training_cfg)
    vae.load_state_dict(torch.load(_VAE_CHECKPOINT, weights_only=True, map_location="cpu"))
    # Freeze VAE — we only train the cross-modal head
    for param in vae.parameters():
        param.requires_grad = False
    print("  VAE loaded and frozen")

    # --- Encode melodies to latent space ---
    print("Encoding melodies to latent vectors (mu) ...")
    latent_vectors = encode_melodies_to_latent(melodies, vae, _MAX_SEQ_LEN)
    print(f"  Latent tensor: {latent_vectors.shape}")

    # --- Derive proxy visual targets ---
    print("Deriving proxy visual targets ...")
    visual_targets_list = derive_visual_targets(melodies)
    visual_targets = visual_params_to_tensor(visual_targets_list)  # (N, 5)
    print(f"  Visual targets tensor: {visual_targets.shape}")

    # --- Build and train cross-modal head ---
    model = CrossModalHead(config)
    optimizer = Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = torch.nn.MSELoss()

    # Normalise hue to [0,1] so all 5 params are on the same scale for MSE
    normalised_targets = visual_targets.clone()
    normalised_targets[:, 0] /= 360.0

    print(
        f"\nTraining CrossModalHead: latent_dim={config.latent_dim}, "
        f"hidden_dims={config.hidden_dims}, "
        f"visual_dim={config.visual_dim}, "
        f"epochs={config.epochs}\n"
    )

    history: list[dict[str, float | int]] = []
    best_epoch = 0
    best_loss = float("inf")

    model.train()
    for epoch in range(config.epochs):
        optimizer.zero_grad()
        predictions = model(latent_vectors)          # (N, visual_dim)
        # Normalise predicted hue to [0,1] to match target scale
        normalised_preds = predictions.clone()
        normalised_preds[:, 0] /= 360.0
        loss: torch.Tensor = loss_fn(normalised_preds, normalised_targets)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()

        epoch_loss = loss.item()
        history.append({"epoch": epoch, "loss": epoch_loss})

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_epoch = epoch
            torch.save(model.state_dict(), _CHECKPOINT_DIR / "cross_modal_latest.pt")

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1:4d}/{config.epochs} | loss={epoch_loss:.6f}")

    # --- Save report ---
    report = {
        "timestamp": datetime.now().isoformat(),
        "config": config.model_dump(),
        "corpus": {
            "num_melodies": len(melodies),
        },
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "final_loss": history[-1]["loss"] if history else None,
        "loss_history": history,
    }
    report_path = _REPORTS_DIR / "cross_modal_training.json"
    report_path.write_text(json.dumps(report, indent=2))

    first_loss = history[0]["loss"] if history else float("nan")
    final_loss = history[-1]["loss"] if history else float("nan")
    decreased = final_loss < first_loss

    print(f"\nDone. Best epoch: {best_epoch + 1} (loss={best_loss:.6f})")
    print(f"Loss decreased: {first_loss:.6f} → {final_loss:.6f} ({decreased})")
    print(f"Checkpoint: {_CHECKPOINT_DIR / 'cross_modal_latest.pt'}")
    print(f"Metrics:    {report_path}")


if __name__ == "__main__":
    main()

"""End-to-end VAE training on the real melody corpus.

Usage:
    python scripts/train_vae.py

Outputs:
    _data/checkpoints/vae_latest.pt  — model state dict
    _data/reports/training.json      — loss curves and best epoch
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

# Allow running from project root without installing
sys.path.insert(0, str(Path(__file__).parent.parent))

from prism.data.augment import augment_dataset
from prism.data.dataset import MelodyDataset, train_val_split
from prism.data.loader import load_melodies
from prism.models.train import train_epoch
from prism.models.vae import MelodyVAE
from prism.schemas.config import AugmentConfig, DataConfig, TrainingConfig, VAEConfig
from prism.schemas.results import EvalMetrics

_DATA_DIR = Path("_data/melodies/imported")
_CHECKPOINT_DIR = Path("_data/checkpoints")
_REPORTS_DIR = Path("_data/reports")

_INPUT_DIM = 2  # (MIDI pitch normalised, beat duration) per timestep


def main() -> None:
    _CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    config = VAEConfig(
        training=TrainingConfig(
            latent_dim=32,
            hidden_dim=128,
            lr=1e-3,
            epochs=50,
            batch_size=16,
            kl_weight=1.0,
        ),
        data=DataConfig(
            data_dir=_DATA_DIR,
            max_seq_len=128,
            train_ratio=0.9,
            seed=42,
        ),
    )
    augment_cfg = AugmentConfig(
        seed=42,
        augmentations_per_melody=3,
        max_transpose=5,
        max_tempo_factor=1.2,
    )

    print(f"Loading melodies from {_DATA_DIR} ...")
    melodies = load_melodies(config.data.data_dir)
    if not melodies:
        raise ValueError(f"No valid melodies found in {_DATA_DIR}")
    print(f"  Loaded {len(melodies)} melodies")

    print("Augmenting dataset ...")
    augmented = augment_dataset(melodies, augment_cfg)
    print(f"  Augmented to {len(augmented)} melodies ({augment_cfg.augmentations_per_melody}x)")

    print("Building dataset ...")
    dataset = MelodyDataset(augmented, config.data)
    train_ds, val_ds = train_val_split(dataset, config.data)
    print(f"  Train: {len(train_ds)}  Val: {len(val_ds)}")

    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        train_ds,
        batch_size=config.training.batch_size,
        shuffle=True,
    )
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        val_ds,
        batch_size=config.training.batch_size,
        shuffle=False,
    )

    model = MelodyVAE(
        input_dim=_INPUT_DIM,
        seq_len=config.data.max_seq_len,
        config=config.training,
    )
    optimizer = Adam(model.parameters(), lr=config.training.lr)

    print(f"\nTraining VAE: latent_dim={config.training.latent_dim}, "
          f"hidden_dim={config.training.hidden_dim}, "
          f"epochs={config.training.epochs}\n")

    train_history: list[dict[str, float | int]] = []
    val_history: list[dict[str, float | int]] = []
    best_epoch = 0
    best_loss = float("inf")

    for epoch in range(config.training.epochs):
        # Train
        train_metrics = train_epoch(model, loader, optimizer, config.training, epoch)
        # Val — forward only, no backward
        model.eval()
        val_total = val_recon = val_kl = 0.0
        val_n = 0
        with torch.no_grad():
            for notes, _labels in val_loader:
                recon, mu, log_var = model(notes)
                _, r, k = model.loss_components(notes, recon, mu, log_var)
                val_total += (r + config.training.kl_weight * k).item()
                val_recon += r.item()
                val_kl += k.item()
                val_n += 1
        model.train()
        val_n = max(val_n, 1)
        val_metrics = EvalMetrics(
            reconstruction_loss=val_recon / val_n,
            kl_loss=val_kl / val_n,
            total_loss=val_total / val_n,
            epoch=epoch,
        )

        train_history.append({
            "epoch": epoch,
            "total": train_metrics.total_loss,
            "recon": train_metrics.reconstruction_loss,
            "kl": train_metrics.kl_loss,
        })
        val_history.append({
            "epoch": epoch,
            "total": val_metrics.total_loss,
            "recon": val_metrics.reconstruction_loss,
            "kl": val_metrics.kl_loss,
        })

        if train_metrics.total_loss < best_loss:
            best_loss = train_metrics.total_loss
            best_epoch = epoch
            torch.save(model.state_dict(), _CHECKPOINT_DIR / "vae_latest.pt")

        print(
            f"Epoch {epoch + 1:3d}/{config.training.epochs} | "
            f"train total={train_metrics.total_loss:.4f}  "
            f"recon={train_metrics.reconstruction_loss:.4f}  "
            f"kl={train_metrics.kl_loss:.4f} | "
            f"val total={val_metrics.total_loss:.4f}"
        )

    # Save metrics
    report = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "latent_dim": config.training.latent_dim,
            "hidden_dim": config.training.hidden_dim,
            "epochs": config.training.epochs,
            "batch_size": config.training.batch_size,
            "kl_weight": config.training.kl_weight,
            "lr": config.training.lr,
            "max_seq_len": config.data.max_seq_len,
            "data_dir": str(config.data.data_dir),
        },
        "corpus": {
            "original_count": len(melodies),
            "augmented_count": len(augmented),
        },
        "best_epoch": best_epoch,
        "best_train_loss": best_loss,
        "train_history": train_history,
        "val_history": val_history,
    }
    report_path = _REPORTS_DIR / "training.json"
    report_path.write_text(json.dumps(report, indent=2))

    print(f"\nDone. Best epoch: {best_epoch + 1} (loss={best_loss:.4f})")
    print(f"Checkpoint: {_CHECKPOINT_DIR / 'vae_latest.pt'}")
    print(f"Metrics:    {report_path}")


if __name__ == "__main__":
    main()

"""Strands-compatible tool wrappers for the Prism VAE pipeline.

Each function uses the @tool decorator and accepts/returns plain Python types
(str, int, float, dict, list) so the LLM can call them with JSON arguments.
"""

from __future__ import annotations

from pathlib import Path

from strands import tool

from prism.agents.experiment_log import list_experiments
from prism.data.loader import load_melodies
from prism.models.train import train
from prism.schemas.config import DataConfig, TrainingConfig, VAEConfig


@tool
def load_corpus(data_dir: str) -> dict:
    """Load melody corpus from a directory and return the count.

    Call this first to verify data is available before training.
    Returns {"count": N, "data_dir": path} on success, or {"error": msg} on failure.
    """
    try:
        path = Path(data_dir)
        if not path.exists():
            return {"error": f"Directory not found: {data_dir}"}
        melodies = load_melodies(path)
        if not melodies:
            return {"error": f"No melody files found in {data_dir}"}
        return {"count": len(melodies), "data_dir": str(path.resolve())}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


@tool
def train_model(
    latent_dim: int,
    hidden_dim: int,
    lr: float,
    epochs: int,
    batch_size: int,
    kl_weight: float,
    data_dir: str,
) -> dict:
    """Train the melody VAE with the given hyperparameters.

    Returns best_epoch, best_loss, a metrics_summary list, and the config used.
    Returns {"error": msg} on failure.

    Args:
        latent_dim:  Latent space dimension (try 8–64).
        hidden_dim:  GRU hidden dimension (try 32–256).
        lr:          Learning rate (try 1e-4 to 1e-2).
        epochs:      Number of training epochs.
        batch_size:  Mini-batch size.
        kl_weight:   KL-divergence weight (0.0 = pure reconstruction).
        data_dir:    Path to melody JSON directory.
    """
    try:
        config = VAEConfig(
            training=TrainingConfig(
                latent_dim=latent_dim,
                hidden_dim=hidden_dim,
                lr=lr,
                epochs=epochs,
                batch_size=batch_size,
                kl_weight=kl_weight,
            ),
            data=DataConfig(data_dir=Path(data_dir)),
        )
        result = train(config)

        best = result.metrics[result.best_epoch]
        metrics_summary = [
            {
                "epoch": m.epoch,
                "total_loss": round(m.total_loss, 6),
                "recon_loss": round(m.reconstruction_loss, 6),
                "kl_loss": round(m.kl_loss, 6),
            }
            for m in result.metrics
        ]

        return {
            "best_epoch": result.best_epoch,
            "best_loss": round(best.total_loss, 6),
            "metrics_summary": metrics_summary,
            "config": {
                "latent_dim": latent_dim,
                "hidden_dim": hidden_dim,
                "lr": lr,
                "epochs": epochs,
                "batch_size": batch_size,
                "kl_weight": kl_weight,
            },
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


@tool
def evaluate_model(
    best_epoch: int,
    best_loss: float,
    recon_loss: float,
    kl_loss: float,
) -> dict:
    """Format an evaluation summary from training metrics.

    Pass values returned by train_model. Returns a human-readable summary dict.
    """
    quality = (
        "excellent" if best_loss < 0.1
        else "good" if best_loss < 0.5
        else "moderate" if best_loss < 1.0
        else "needs improvement"
    )
    kl_ratio = kl_loss / best_loss if best_loss > 0 else 0.0

    return {
        "best_epoch": best_epoch,
        "best_total_loss": round(best_loss, 6),
        "reconstruction_loss": round(recon_loss, 6),
        "kl_loss": round(kl_loss, 6),
        "quality": quality,
        "kl_fraction": round(kl_ratio, 3),
        "summary": (
            f"Best result at epoch {best_epoch}: total loss {best_loss:.4f} ({quality}). "
            f"Reconstruction loss {recon_loss:.4f}, KL loss {kl_loss:.4f} "
            f"({kl_ratio:.1%} of total)."
        ),
    }


@tool
def cross_modal_map(
    hue: float,
    saturation: float,
    brightness: float,
    motion: float,
    texture: float,
) -> dict:
    """Describe the visual character implied by a set of VisualParams.

    All inputs are floats in [0, 1]. Returns a human-readable description
    of the colour mood, motion feel, and texture quality.
    """
    # Colour temperature: hue<0.1 or >0.9 → red/warm; 0.3–0.7 → cool
    if hue < 0.1 or hue > 0.9:
        colour_temp = "warm red"
    elif hue < 0.2:
        colour_temp = "warm orange"
    elif hue < 0.35:
        colour_temp = "warm yellow-green"
    elif hue < 0.55:
        colour_temp = "cool green-cyan"
    elif hue < 0.7:
        colour_temp = "cool blue"
    else:
        colour_temp = "cool violet"

    sat_desc = "vivid" if saturation > 0.7 else "muted" if saturation < 0.3 else "balanced"
    bri_desc = "bright" if brightness > 0.7 else "dark" if brightness < 0.3 else "medium"
    motion_desc = "high motion" if motion > 0.6 else "slow drift" if motion < 0.3 else "gentle flow"
    tex_desc = "rough texture" if texture > 0.7 else "smooth" if texture < 0.3 else "subtle texture"

    description = (
        f"{sat_desc} {colour_temp} palette, {bri_desc}, with {motion_desc} and {tex_desc}"
    )

    return {
        "description": description,
        "hue": hue,
        "saturation": saturation,
        "brightness": brightness,
        "motion": motion,
        "texture": texture,
        "colour_temperature": colour_temp,
        "saturation_quality": sat_desc,
        "brightness_quality": bri_desc,
        "motion_quality": motion_desc,
        "texture_quality": tex_desc,
    }


@tool
def suggest_next_experiment(experiments_dir: str) -> dict:
    """Read experiment history and suggest what to try next.

    Loads past experiment logs from experiments_dir and returns a summary of
    results so the LLM can reason about what hyperparameters to change.
    Returns {"experiments": [...], "suggestion_context": str} or {"error": msg}.
    """
    try:
        logs = list_experiments(Path(experiments_dir))
        if not logs:
            return {
                "experiments": [],
                "suggestion_context": (
                    "No experiments recorded yet. "
                    "Start with a baseline: latent_dim=16, hidden_dim=64, lr=1e-3, epochs=10."
                ),
            }

        summaries = []
        for log in logs:
            best_idx = log.result.best_epoch
            best_m = next(
                (m for m in log.result.metrics if m.epoch == best_idx),
                log.result.metrics[-1],
            )
            summaries.append({
                "experiment_id": log.experiment_id,
                "timestamp": log.result.timestamp.isoformat(),
                "latent_dim": log.result.config.latent_dim,
                "hidden_dim": log.result.config.hidden_dim,
                "lr": log.result.config.lr,
                "epochs": log.result.config.epochs,
                "kl_weight": log.result.config.kl_weight,
                "best_epoch": best_idx,
                "best_total_loss": round(best_m.total_loss, 6),
                "notes": log.result.notes,
            })

        best = min(summaries, key=lambda s: s["best_total_loss"])
        context = (
            f"You have {len(summaries)} experiment(s). "
            f"Best so far: loss={best['best_total_loss']:.4f} with "
            f"latent_dim={best['latent_dim']}, hidden_dim={best['hidden_dim']}, "
            f"lr={best['lr']}, kl_weight={best['kl_weight']}. "
            "Consider trying a larger latent space, lower KL weight, or different learning rate."
        )

        return {"experiments": summaries, "suggestion_context": context}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}

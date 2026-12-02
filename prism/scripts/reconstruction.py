"""Reconstruction accuracy: encode → decode → compare original vs reconstructed melody.

Usage:
    python scripts/reconstruction.py

Outputs:
    _data/reports/reconstruction.json  — per-melody and aggregate metrics
    Prints summary: pitch accuracy, duration accuracy, MSE
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from prism.data.dataset import MelodyDataset
from prism.data.encoder import encode_notes, pad_or_truncate
from prism.data.loader import load_melodies
from prism.models.vae import MelodyVAE
from prism.schemas.config import DataConfig, TrainingConfig

_DATA_DIR = Path("_data/melodies/imported")
_CHECKPOINT = Path("_data/checkpoints/vae_latest.pt")
_REPORTS_DIR = Path("_data/reports")
_INPUT_DIM = 2
_MAX_SEQ_LEN = 128
_PITCH_TOL = 1.0   # MIDI units — within 1 semitone counts as correct
_DUR_TOL = 0.5     # beats — within half a beat counts as correct
_N_MELODIES = 20


def _melody_metrics(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
) -> dict[str, float]:
    """Compare a single pair of (seq_len, 2) tensors.

    Skips fully-zero timesteps (padding). Returns pitch_acc, dur_acc, mse.
    """
    # Identify non-padding rows (at least one non-zero value)
    active = (original.abs().sum(dim=1) > 0)
    n_active = int(active.sum().item())

    if n_active == 0:
        return {"pitch_acc": 0.0, "dur_acc": 0.0, "mse": 0.0, "n_notes": 0}

    orig_active = original[active]       # (n_active, 2)
    recon_active = reconstructed[active] # (n_active, 2)

    # Pitch accuracy: round both to nearest int and compare
    orig_pitch = orig_active[:, 0].round()
    recon_pitch = recon_active[:, 0].round()
    pitch_match = (orig_pitch == recon_pitch).float().mean().item()

    # Duration accuracy: within tolerance
    dur_diff = (orig_active[:, 1] - recon_active[:, 1]).abs()
    dur_match = (dur_diff <= _DUR_TOL).float().mean().item()

    # Overall MSE across active region
    mse = torch.nn.functional.mse_loss(recon_active, orig_active).item()

    return {
        "pitch_acc": float(pitch_match),
        "dur_acc": float(dur_match),
        "mse": float(mse),
        "n_notes": n_active,
    }


def main() -> None:
    if not _CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {_CHECKPOINT}")

    config = TrainingConfig(
        latent_dim=32,
        hidden_dim=128,
        lr=1e-3,
        epochs=50,
        batch_size=16,
        kl_weight=1.0,
    )

    print(f"Loading melodies from {_DATA_DIR} ...")
    all_melodies = load_melodies(_DATA_DIR)
    if not all_melodies:
        raise ValueError(f"No melodies found in {_DATA_DIR}")

    melodies = all_melodies[:_N_MELODIES]
    print(f"  Using {len(melodies)} of {len(all_melodies)} available")

    model = MelodyVAE(input_dim=_INPUT_DIM, seq_len=_MAX_SEQ_LEN, config=config)
    state = torch.load(_CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f"  Loaded checkpoint from {_CHECKPOINT}")

    per_melody: list[dict[str, object]] = []

    with torch.no_grad():
        for i, melody in enumerate(melodies):
            # Encode to padded tensor (seq_len, 2) → add batch dim
            raw = encode_notes(melody)
            padded = pad_or_truncate(raw, _MAX_SEQ_LEN)        # (128, 2)
            x = padded.unsqueeze(0)                             # (1, 128, 2)

            # Encode: use mu for deterministic reconstruction
            mu, _log_var = model.encoder(x)                    # (1, latent_dim)
            reconstructed = model.decoder(mu)                  # (1, 128, 2)

            orig = x.squeeze(0)         # (128, 2)
            recon = reconstructed.squeeze(0)  # (128, 2)

            metrics = _melody_metrics(orig, recon)
            entry: dict[str, object] = {
                "index": i,
                "title": melody.title,
                **metrics,
            }
            per_melody.append(entry)

    # Aggregate over melodies that have at least one note
    valid = [m for m in per_melody if m["n_notes"] > 0]
    n_valid = len(valid)

    if n_valid == 0:
        print("No valid melodies to aggregate.")
        return

    avg_pitch = sum(float(m["pitch_acc"]) for m in valid) / n_valid  # type: ignore[arg-type]
    avg_dur = sum(float(m["dur_acc"]) for m in valid) / n_valid      # type: ignore[arg-type]
    avg_mse = sum(float(m["mse"]) for m in valid) / n_valid          # type: ignore[arg-type]

    aggregate = {
        "n_melodies": n_valid,
        "avg_pitch_acc": avg_pitch,
        "avg_dur_acc": avg_dur,
        "avg_mse": avg_mse,
        "pitch_tol_semitones": _PITCH_TOL,
        "dur_tol_beats": _DUR_TOL,
    }

    report = {
        "aggregate": aggregate,
        "per_melody": per_melody,
    }

    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = _REPORTS_DIR / "reconstruction.json"
    report_path.write_text(json.dumps(report, indent=2))

    print(
        f"\nAverage pitch accuracy: {avg_pitch * 100:.1f}%, "
        f"duration accuracy: {avg_dur * 100:.1f}%, "
        f"MSE: {avg_mse:.4f}"
    )
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()

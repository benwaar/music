#!/usr/bin/env python
"""Generate spectrogram samples from a trained GAN model and reconstruct audio.

For unconditional models (vanilla_gan, wgan_gp) samples are generated purely
from noise.  For conditional/translation models (cyclegan, pix2pix) source
spectrograms are drawn from the dataset — provide --data-dir.

Outputs per sample in --output-dir/{model_name}/:
    {i:04d}_spec.pt      — generated spectrogram tensor (1, 128, 128)
    {i:04d}_spec.png     — spectrogram image
    {i:04d}_audio.wav    — reconstructed audio (Griffin-Lim)

Usage:
    python scripts/generate_samples.py \\
        --model-type vanilla_gan \\
        --checkpoint checkpoints/gan_epoch_050.pt \\
        --num-samples 8

    python scripts/generate_samples.py \\
        --model-type cyclegan \\
        --checkpoint checkpoints/cyclegan/cyclegan_epoch_100.pt \\
        --data-dir _data/segments \\
        --num-samples 8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.serialization

torch.serialization.add_safe_globals([__import__("pathlib").PosixPath])

# Project root on sys.path so we can import bloom.* from scripts/.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bloom.data.vocoder import save_audio, spectrogram_to_audio
from bloom.viz.spectrograms import plot_spectrograms

# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def _get_device() -> torch.device:
    """Return MPS, CUDA, or CPU device."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Normalisation stat helpers
# ---------------------------------------------------------------------------

def _load_norm_stats(data_dir: Path) -> tuple[float, float]:
    """Load global_min and global_max from metadata.json in data_dir.

    Args:
        data_dir: Directory containing metadata.json.

    Returns:
        (global_min, global_max) tuple.

    Raises:
        FileNotFoundError: If metadata.json is not present.
    """
    meta_path = data_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"metadata.json not found at {meta_path}. "
            "Pass --data-dir pointing to the spectrograms directory."
        )
    with open(meta_path) as fh:
        meta = json.load(fh)
    return float(meta["normalisation"]["min"]), float(meta["normalisation"]["max"])


# ---------------------------------------------------------------------------
# Source spectrogram loader (for translation models)
# ---------------------------------------------------------------------------

def _load_source_specs(
    data_dir: Path,
    num_samples: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample num_samples spectrograms from the dataset for translation.

    Args:
        data_dir: Spectrograms root with metadata.json.
        num_samples: How many samples to draw.
        device: Torch device to place tensors on.

    Returns:
        Tensor of shape (num_samples, 1, 128, 128).
    """
    from bloom.data.spectrograms import SpectrogramDataset  # noqa: PLC0415
    from bloom.models.train_gan import _crop_or_pad  # noqa: PLC0415

    dataset = SpectrogramDataset(data_dir, split="test")
    indices = torch.randperm(len(dataset))[:num_samples].tolist()
    specs = []
    for idx in indices:
        spec, _ = dataset[idx]
        spec = _crop_or_pad(spec)
        specs.append(spec)
    return torch.stack(specs).to(device)


# ---------------------------------------------------------------------------
# Generator loaders (return callable: input → spectrogram)
# ---------------------------------------------------------------------------

def _load_vanilla_gan(
    checkpoint: Path,
    device: torch.device,
) -> Callable[[int], torch.Tensor]:
    """Load vanilla GAN Generator from checkpoint.

    Returns:
        Function (num_samples) → Tensor (num_samples, 1, 128, 128).
    """
    from bloom.models.gan import Generator  # noqa: PLC0415

    gen = Generator().to(device)
    ckpt = torch.load(str(checkpoint), map_location=device, weights_only=True)
    gen.load_state_dict(ckpt["generator_state"])
    gen.eval()

    def generate(num_samples: int) -> torch.Tensor:
        with torch.no_grad():
            z = torch.randn(num_samples, gen.latent_dim, device=device)
            result: torch.Tensor = gen(z)
            return result

    return generate


def _load_wgan_gp(
    checkpoint: Path,
    device: torch.device,
) -> Callable[[int], torch.Tensor]:
    """Load WGAN-GP Generator from checkpoint.

    Returns:
        Function (num_samples) → Tensor (num_samples, 1, 128, 128).
    """
    from bloom.models.wgan import Generator  # noqa: PLC0415

    gen = Generator().to(device)
    ckpt = torch.load(str(checkpoint), map_location=device, weights_only=True)
    gen.load_state_dict(ckpt["generator_state"])
    gen.eval()

    def generate(num_samples: int) -> torch.Tensor:
        with torch.no_grad():
            z = torch.randn(num_samples, gen.latent_dim, device=device)
            result: torch.Tensor = gen(z)
            return result

    return generate


def _load_cyclegan(
    checkpoint: Path,
    device: torch.device,
    direction: str,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Load a CycleGAN generator from checkpoint.

    Args:
        checkpoint: Path to checkpoint file.
        device: Torch device.
        direction: 'ab' for G_AB (SID→MOD) or 'ba' for G_BA (MOD→SID).

    Returns:
        Function (source_specs) → Tensor (N, 1, 128, 128).
    """
    from bloom.models.cyclegan import Generator  # noqa: PLC0415

    gen = Generator().to(device)
    ckpt = torch.load(str(checkpoint), map_location=device, weights_only=True)
    key = "g_ab_state" if direction == "ab" else "g_ba_state"
    gen.load_state_dict(ckpt[key])
    gen.eval()

    def generate(source: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            result: torch.Tensor = gen(source.to(device))
            return result

    return generate


def _load_pix2pix(
    checkpoint: Path,
    device: torch.device,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Load a pix2pix UNetGenerator from checkpoint.

    Returns:
        Function (source_specs) → Tensor (N, 1, 128, 128).
    """
    from bloom.models.pix2pix import UNetGenerator  # noqa: PLC0415

    gen = UNetGenerator().to(device)
    ckpt = torch.load(str(checkpoint), map_location=device, weights_only=True)
    gen.load_state_dict(ckpt["generator_state"])
    gen.eval()

    def generate(source: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            result: torch.Tensor = gen(source.to(device))
            return result

    return generate


# ---------------------------------------------------------------------------
# Main generate pipeline
# ---------------------------------------------------------------------------

def generate_samples(
    model_type: str,
    checkpoint: Path,
    output_dir: Path,
    num_samples: int,
    data_dir: Path | None,
    cyclegan_direction: str,
    global_min: float,
    global_max: float,
) -> None:
    """Generate spectrograms and reconstruct audio for a single model.

    Args:
        model_type: One of 'vanilla_gan', 'wgan_gp', 'cyclegan', 'pix2pix'.
        checkpoint: Path to model checkpoint.
        output_dir: Directory to write samples into.
        num_samples: Number of samples to generate.
        data_dir: Dataset directory (required for cyclegan/pix2pix).
        cyclegan_direction: 'ab' or 'ba' for cyclegan.
        global_min: Min dB for denormalisation.
        global_max: Max dB for denormalisation.
    """
    device = _get_device()
    print(f"Device: {device}")

    output_dir.mkdir(parents=True, exist_ok=True)

    if model_type == "vanilla_gan":
        loader = _load_vanilla_gan(checkpoint, device)
        specs = loader(num_samples)
        sources: torch.Tensor | None = None

    elif model_type == "wgan_gp":
        loader = _load_wgan_gp(checkpoint, device)
        specs = loader(num_samples)
        sources = None

    elif model_type == "cyclegan":
        if data_dir is None:
            raise ValueError("--data-dir is required for cyclegan")
        sources = _load_source_specs(data_dir, num_samples, device)
        loader_cg = _load_cyclegan(checkpoint, device, cyclegan_direction)
        specs = loader_cg(sources)

    elif model_type == "pix2pix":
        if data_dir is None:
            raise ValueError("--data-dir is required for pix2pix")
        sources = _load_source_specs(data_dir, num_samples, device)
        loader_pp = _load_pix2pix(checkpoint, device)
        specs = loader_pp(sources)

    else:
        raise ValueError(
            f"Unknown model_type '{model_type}'. "
            "Choose from: vanilla_gan, wgan_gp, cyclegan, pix2pix"
        )

    for i in range(num_samples):
        spec = specs[i]  # (1, 128, 128)

        # Save raw spectrogram tensor.
        torch.save(spec.cpu(), str(output_dir / f"{i:04d}_spec.pt"))

        # Build panels for PNG: source (if available), generated, reconstructed.
        spec_np = spec.squeeze(0).cpu().numpy()
        waveform = spectrogram_to_audio(spec_np, global_min, global_max)

        # Reconstruct audio → spectrogram for the third panel.
        import librosa  # noqa: PLC0415
        from bloom.data.spectrograms import HOP_LENGTH, N_FFT, N_MELS, SR  # noqa: PLC0415

        S_recon = librosa.feature.melspectrogram(
            y=waveform, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
        )
        S_recon_db = librosa.power_to_db(S_recon, ref=np.max)
        S_recon_norm = (
            2.0 * (S_recon_db - global_min) / (global_max - global_min) - 1.0
        )

        if sources is not None:
            panel_specs = [
                sources[i].squeeze(0).cpu().numpy(),
                spec_np,
                S_recon_norm,
            ]
            panel_titles = ["Source", "Generated", "Reconstructed"]
        else:
            panel_specs = [spec_np, S_recon_norm]
            panel_titles = ["Generated", "Reconstructed"]

        plot_spectrograms(
            specs=panel_specs,
            titles=panel_titles,
            save_path=output_dir / f"{i:04d}_spec.png",
        )

        save_audio(waveform, output_dir / f"{i:04d}_audio.wav")
        print(f"  [{i + 1}/{num_samples}] saved to {output_dir / f'{i:04d}_audio.wav'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate GAN samples and reconstruct audio."
    )
    p.add_argument(
        "--model-type",
        required=True,
        choices=["vanilla_gan", "wgan_gp", "cyclegan", "pix2pix"],
        help="Model architecture.",
    )
    p.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Path to .pt checkpoint file.",
    )
    p.add_argument(
        "--num-samples",
        type=int,
        default=8,
        help="Number of samples to generate (default: 8).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory. Defaults to "
            "_data/samples/{model_type}/."
        ),
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=(
            "Dataset spectrograms directory (required for cyclegan/pix2pix). "
            "Must contain metadata.json."
        ),
    )
    p.add_argument(
        "--cyclegan-direction",
        choices=["ab", "ba"],
        default="ab",
        help="CycleGAN translation direction: ab=SID→MOD, ba=MOD→SID (default: ab).",
    )
    p.add_argument(
        "--global-min",
        type=float,
        default=None,
        help="Dataset global min dB (overrides metadata.json).",
    )
    p.add_argument(
        "--global-max",
        type=float,
        default=None,
        help="Dataset global max dB (overrides metadata.json).",
    )
    return p.parse_args()


def main() -> None:
    """Entry point."""
    args = _parse_args()

    output_dir = args.output_dir or (
        _REPO_ROOT / "_data" / "samples" / args.model_type
    )

    # Resolve normalisation stats.
    if args.global_min is not None and args.global_max is not None:
        global_min, global_max = args.global_min, args.global_max
    elif args.data_dir is not None:
        global_min, global_max = _load_norm_stats(args.data_dir)
    else:
        # Fallback: typical dB range for chip-tune spectrograms.
        print(
            "Warning: no --data-dir or --global-min/--global-max provided. "
            "Using fallback dB range (-80, 0). Pass --data-dir for accurate stats."
        )
        global_min, global_max = -80.0, 0.0

    print(f"Model type : {args.model_type}")
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Samples    : {args.num_samples}")
    print(f"Output     : {output_dir}")
    print(f"Norm stats : min={global_min:.1f} max={global_max:.1f}")

    generate_samples(
        model_type=args.model_type,
        checkpoint=args.checkpoint,
        output_dir=output_dir,
        num_samples=args.num_samples,
        data_dir=args.data_dir,
        cyclegan_direction=args.cyclegan_direction,
        global_min=global_min,
        global_max=global_max,
    )
    print("Done.")


if __name__ == "__main__":
    main()

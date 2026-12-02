"""Spectrogram visualisation utilities.

Saves side-by-side PNG plots of original / generated / reconstructed
spectrograms.  All functions accept numpy arrays or torch Tensors —
conversion is handled internally.

Backend is set to Agg (non-interactive) so the functions are safe to call
from scripts and training loops.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Must be set before importing pyplot.
import matplotlib.pyplot as plt
import numpy as np

try:
    import torch as _torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


def _to_numpy(spec: object) -> np.ndarray:
    """Squeeze a spectrogram tensor/array to a 2-D float32 numpy array.

    Args:
        spec: Numpy array or torch Tensor of shape (N_MELS, T),
              (1, N_MELS, T), or (B, 1, N_MELS, T) with B=1.

    Returns:
        2-D float32 array of shape (N_MELS, T).
    """
    if _TORCH_AVAILABLE:
        import torch  # noqa: PLC0415
        if isinstance(spec, torch.Tensor):
            spec = spec.squeeze().cpu().numpy()
    arr = np.array(spec, dtype=np.float32)
    # Squeeze leading dims until 2-D.
    while arr.ndim > 2:
        arr = arr.squeeze(0)
    return arr


def plot_spectrograms(
    specs: list[object],
    titles: list[str],
    save_path: Path,
    *,
    figsize_per_panel: tuple[float, float] = (4.0, 3.0),
    cmap: str = "magma",
) -> None:
    """Plot a row of spectrograms side-by-side and save to PNG.

    Args:
        specs: List of spectrograms as numpy arrays or torch Tensors.
               Each is squeezed to 2-D (N_MELS, T) internally.
        titles: Panel titles — must match the length of specs.
        save_path: Output PNG path.  Parent directories are created.
        figsize_per_panel: (width, height) in inches per panel.
        cmap: Matplotlib colourmap.

    Raises:
        ValueError: If specs and titles have different lengths.
    """
    if len(specs) != len(titles):
        raise ValueError(
            f"specs and titles length mismatch: {len(specs)} vs {len(titles)}"
        )
    if not specs:
        raise ValueError("specs list must not be empty")

    n = len(specs)
    fig, axes = plt.subplots(
        1, n, figsize=(figsize_per_panel[0] * n, figsize_per_panel[1])
    )
    # plt.subplots returns a bare Axes when n==1 — normalise to list.
    axes_list = [axes] if n == 1 else list(axes)

    for ax, spec, title in zip(axes_list, specs, titles):
        arr = _to_numpy(spec)
        ax.imshow(arr, aspect="auto", origin="lower", cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(
    original: object,
    generated: object,
    reconstructed: object,
    save_path: Path,
    *,
    cmap: str = "magma",
) -> None:
    """3-panel comparison: original | generated | reconstructed.

    Convenience wrapper around plot_spectrograms for the common
    three-panel layout used in GAN evaluation.

    Args:
        original: Input spectrogram (from dataset).
        generated: Spectrogram output by the GAN.
        reconstructed: Spectrogram reconstructed via vocoder round-trip.
        save_path: Output PNG path.
        cmap: Matplotlib colourmap.
    """
    plot_spectrograms(
        specs=[original, generated, reconstructed],
        titles=["Original", "Generated", "Reconstructed"],
        save_path=save_path,
        cmap=cmap,
    )

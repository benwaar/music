"""Latent space utilities: encode corpus, 2D visualisation, and interpolation."""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from prism.data.dataset import MelodyDataset
from prism.models.vae import MelodyVAE


def encode_corpus(
    model: MelodyVAE,
    dataset: MelodyDataset,
) -> npt.NDArray[np.float32]:
    """Run all melodies through the encoder and collect mu vectors.

    Args:
        model: Trained MelodyVAE.
        dataset: Full corpus as a MelodyDataset.

    Returns:
        ndarray of shape (n_melodies, latent_dim).
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    mus: list[npt.NDArray[np.float32]] = []
    with torch.no_grad():
        for notes, _ in loader:
            mu, _ = model.encoder(notes)
            mus.append(mu.cpu().numpy())
    return np.concatenate(mus, axis=0)


def plot_latent_2d(
    embeddings: npt.NDArray[np.float32],
    labels: npt.NDArray[np.float32],
    dim_name: str,
    out_path: Path | str,
) -> None:
    """Reduce to 2D via t-SNE and produce a scatter plot coloured by one label dim.

    Args:
        embeddings: (n, latent_dim) array from encode_corpus.
        labels: (n,) float array — one label dimension per sample.
        dim_name: Human-readable name for the colour axis label.
        out_path: File path to save the PNG/SVG plot.
    """
    import matplotlib
    matplotlib.use("Agg")  # headless — no display required
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE  # type: ignore[import-untyped]

    n_samples = embeddings.shape[0]
    # t-SNE perplexity must be < n_samples; clamp to a safe value.
    perplexity = min(30, max(5, n_samples - 1))
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    xy: npt.NDArray[np.float32] = tsne.fit_transform(embeddings).astype(np.float32)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(xy[:, 0], xy[:, 1], c=labels, cmap="viridis", s=30, alpha=0.8)
    plt.colorbar(scatter, ax=ax, label=dim_name)
    ax.set_title(f"Latent space — {dim_name}")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def interpolate(
    model: MelodyVAE,
    z1: Tensor,
    z2: Tensor,
    steps: int,
) -> list[Tensor]:
    """Linear interpolation between two latent points, decoding each step.

    Args:
        model: Trained MelodyVAE.
        z1: Starting latent vector, shape (latent_dim,).
        z2: Ending latent vector, shape (latent_dim,).
        steps: Number of interpolation steps (inclusive of endpoints).

    Returns:
        List of ``steps`` decoded tensors, each shape (seq_len, input_dim).
    """
    model.eval()
    result: list[Tensor] = []
    with torch.no_grad():
        for i in range(steps):
            t = i / max(steps - 1, 1)
            z = (1.0 - t) * z1 + t * z2          # (latent_dim,)
            decoded = model.decoder(z.unsqueeze(0))  # (1, seq_len, input_dim)
            result.append(decoded.squeeze(0))        # (seq_len, input_dim)
    return result

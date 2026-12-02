"""Tests for bloom.viz.spectrograms.

Covers:
- plot_spectrograms creates a PNG file on disk
- plot_comparison creates a PNG file on disk
- Both functions handle numpy arrays and torch tensors
- Error cases: mismatched lengths, empty lists
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rand_spec_np(shape: tuple[int, int] = (128, 128)) -> np.ndarray:
    """Return a random float32 numpy spectrogram in [-1, 1]."""
    return (np.random.rand(*shape).astype(np.float32) * 2.0 - 1.0)


def _rand_spec_tensor(shape: tuple[int, int] = (128, 128)) -> torch.Tensor:
    """Return a random torch Tensor with channel dim (1, H, W)."""
    return torch.rand(1, *shape) * 2.0 - 1.0


# ---------------------------------------------------------------------------
# plot_spectrograms
# ---------------------------------------------------------------------------

class TestPlotSpectrograms:
    def test_creates_png_numpy(self, tmp_path: Path) -> None:
        from bloom.viz.spectrograms import plot_spectrograms

        specs = [_rand_spec_np(), _rand_spec_np()]
        titles = ["A", "B"]
        out = tmp_path / "out.png"
        plot_spectrograms(specs=specs, titles=titles, save_path=out)
        assert out.exists(), "PNG not created"
        assert out.stat().st_size > 0, "PNG is empty"

    def test_creates_png_tensor(self, tmp_path: Path) -> None:
        from bloom.viz.spectrograms import plot_spectrograms

        specs = [_rand_spec_tensor(), _rand_spec_tensor()]
        titles = ["X", "Y"]
        out = tmp_path / "tensor.png"
        plot_spectrograms(specs=specs, titles=titles, save_path=out)
        assert out.exists()

    def test_single_panel(self, tmp_path: Path) -> None:
        from bloom.viz.spectrograms import plot_spectrograms

        out = tmp_path / "single.png"
        plot_spectrograms(specs=[_rand_spec_np()], titles=["Only"], save_path=out)
        assert out.exists()

    def test_mixed_numpy_tensor(self, tmp_path: Path) -> None:
        """Mix of numpy and torch inputs in the same call."""
        from bloom.viz.spectrograms import plot_spectrograms

        out = tmp_path / "mixed.png"
        plot_spectrograms(
            specs=[_rand_spec_np(), _rand_spec_tensor()],
            titles=["np", "torch"],
            save_path=out,
        )
        assert out.exists()

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        from bloom.viz.spectrograms import plot_spectrograms

        out = tmp_path / "nested" / "deep" / "out.png"
        plot_spectrograms(specs=[_rand_spec_np()], titles=["T"], save_path=out)
        assert out.exists()

    def test_mismatched_lengths_raises(self, tmp_path: Path) -> None:
        from bloom.viz.spectrograms import plot_spectrograms

        with pytest.raises(ValueError, match="length mismatch"):
            plot_spectrograms(
                specs=[_rand_spec_np(), _rand_spec_np()],
                titles=["only one"],
                save_path=tmp_path / "err.png",
            )

    def test_empty_specs_raises(self, tmp_path: Path) -> None:
        from bloom.viz.spectrograms import plot_spectrograms

        with pytest.raises(ValueError):
            plot_spectrograms(
                specs=[],
                titles=[],
                save_path=tmp_path / "empty.png",
            )

    def test_3d_numpy_input(self, tmp_path: Path) -> None:
        """(1, H, W) numpy array is squeezed correctly."""
        from bloom.viz.spectrograms import plot_spectrograms

        spec = _rand_spec_np()[np.newaxis, ...]  # (1, 128, 128)
        out = tmp_path / "3d.png"
        plot_spectrograms(specs=[spec], titles=["3d"], save_path=out)
        assert out.exists()

    def test_batch_tensor_input(self, tmp_path: Path) -> None:
        """(1, 1, H, W) tensor is squeezed to 2D without error."""
        from bloom.viz.spectrograms import plot_spectrograms

        spec = _rand_spec_tensor().unsqueeze(0)  # (1, 1, 128, 128)
        out = tmp_path / "batch.png"
        plot_spectrograms(specs=[spec], titles=["batch"], save_path=out)
        assert out.exists()


# ---------------------------------------------------------------------------
# plot_comparison
# ---------------------------------------------------------------------------

class TestPlotComparison:
    def test_creates_png(self, tmp_path: Path) -> None:
        from bloom.viz.spectrograms import plot_comparison

        out = tmp_path / "comparison.png"
        plot_comparison(
            original=_rand_spec_np(),
            generated=_rand_spec_np(),
            reconstructed=_rand_spec_np(),
            save_path=out,
        )
        assert out.exists()
        assert out.stat().st_size > 0

    def test_accepts_tensors(self, tmp_path: Path) -> None:
        from bloom.viz.spectrograms import plot_comparison

        out = tmp_path / "cmp_tensor.png"
        plot_comparison(
            original=_rand_spec_tensor(),
            generated=_rand_spec_tensor(),
            reconstructed=_rand_spec_tensor(),
            save_path=out,
        )
        assert out.exists()

    def test_mixed_types(self, tmp_path: Path) -> None:
        from bloom.viz.spectrograms import plot_comparison

        out = tmp_path / "cmp_mixed.png"
        plot_comparison(
            original=_rand_spec_np(),
            generated=_rand_spec_tensor(),
            reconstructed=_rand_spec_np(),
            save_path=out,
        )
        assert out.exists()

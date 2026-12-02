"""Tests for prism.viz.latent: encode_corpus, interpolate, and plot_latent_2d."""

from pathlib import Path

import numpy as np
import torch
import pytest

from prism.schemas.config import DataConfig, TrainingConfig
from prism.schemas.melody import Analysis, Melody, Note
from prism.data.dataset import MelodyDataset
from prism.models.vae import MelodyVAE
from prism.viz.latent import encode_corpus, interpolate, plot_latent_2d

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

INPUT_DIM = 2       # note encoding: (MIDI, beats)
SEQ_LEN = 8
LATENT_DIM = 4
HIDDEN_DIM = 16


def _make_note(pitch: str = "C4", beats: float = 1.0) -> Note:
    return Note(note=pitch, beats=beats)


def _make_melody(n_notes: int = 4) -> Melody:
    pitches = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]
    notes = [_make_note(pitches[i % len(pitches)]) for i in range(n_notes)]
    return Melody(
        title="test",
        tempo=120,
        analysis=Analysis(mood="calm"),
        notes=notes,
    )


@pytest.fixture()
def config() -> DataConfig:
    return DataConfig(data_dir=Path("/tmp"), max_seq_len=SEQ_LEN)


@pytest.fixture()
def training_config() -> TrainingConfig:
    return TrainingConfig(latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM)


@pytest.fixture()
def dataset(config: DataConfig) -> MelodyDataset:
    melodies = [_make_melody(4) for _ in range(6)]
    return MelodyDataset(melodies, config)


@pytest.fixture()
def model(training_config: TrainingConfig) -> MelodyVAE:
    return MelodyVAE(input_dim=INPUT_DIM, seq_len=SEQ_LEN, config=training_config)


# ---------------------------------------------------------------------------
# encode_corpus
# ---------------------------------------------------------------------------

def test_encode_corpus_shape(model: MelodyVAE, dataset: MelodyDataset) -> None:
    """encode_corpus should return (n_samples, latent_dim)."""
    embeddings = encode_corpus(model, dataset)
    assert embeddings.shape == (len(dataset), LATENT_DIM)


def test_encode_corpus_dtype(model: MelodyVAE, dataset: MelodyDataset) -> None:
    """Embeddings should be float32."""
    embeddings = encode_corpus(model, dataset)
    assert embeddings.dtype == np.float32


def test_encode_corpus_no_grad(model: MelodyVAE, dataset: MelodyDataset) -> None:
    """encode_corpus should not accumulate gradients (model stays in eval mode)."""
    encode_corpus(model, dataset)
    # If this doesn't raise, no gradient tracking was forced
    assert not model.training


# ---------------------------------------------------------------------------
# interpolate
# ---------------------------------------------------------------------------

def test_interpolate_step_count(model: MelodyVAE) -> None:
    """interpolate should return exactly `steps` tensors."""
    z1 = torch.zeros(LATENT_DIM)
    z2 = torch.ones(LATENT_DIM)
    for steps in [1, 5, 10]:
        out = interpolate(model, z1, z2, steps)
        assert len(out) == steps, f"expected {steps} outputs, got {len(out)}"


def test_interpolate_output_shape(model: MelodyVAE) -> None:
    """Each decoded step should have shape (seq_len, input_dim)."""
    z1 = torch.zeros(LATENT_DIM)
    z2 = torch.ones(LATENT_DIM)
    out = interpolate(model, z1, z2, steps=4)
    for step_tensor in out:
        assert step_tensor.shape == (SEQ_LEN, INPUT_DIM)


def test_interpolate_endpoints(model: MelodyVAE) -> None:
    """With steps=1 the single output corresponds to z1 (t=0)."""
    z1 = torch.full((LATENT_DIM,), 2.0)
    z2 = torch.full((LATENT_DIM,), 8.0)
    out_one = interpolate(model, z1, z2, steps=1)
    out_z1 = interpolate(model, z1, z1, steps=1)
    # Both calls used t=0, so decoded(z1) == decoded(z1)
    assert torch.allclose(out_one[0], out_z1[0])


def test_interpolate_no_grad(model: MelodyVAE) -> None:
    """interpolate should not create a gradient graph."""
    z1 = torch.zeros(LATENT_DIM)
    z2 = torch.ones(LATENT_DIM)
    out = interpolate(model, z1, z2, steps=3)
    for t in out:
        assert not t.requires_grad


# ---------------------------------------------------------------------------
# plot_latent_2d
# ---------------------------------------------------------------------------

def test_plot_latent_2d_creates_file(tmp_path: Path) -> None:
    """plot_latent_2d should produce a file at out_path."""
    rng = np.random.default_rng(0)
    n = 10
    embeddings = rng.standard_normal((n, LATENT_DIM)).astype(np.float32)
    labels = rng.random(n).astype(np.float32)
    out = tmp_path / "latent.png"
    plot_latent_2d(embeddings, labels, dim_name="mood", out_path=out)
    assert out.exists()
    assert out.stat().st_size > 0

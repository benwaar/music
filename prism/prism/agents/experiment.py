"""PydanticAI experiment agent.

The agent parses a natural-language (or dict-like) training request into a
TrainingRequest, then runs the full VAE pipeline and returns ExperimentResult.

Provider selection is done via prism.agents.provider; pass a custom model for
testing or multi-provider overrides.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field
from pydantic_ai import Agent, models

from prism.agents.provider import get_model
from prism.data.loader import load_melodies
from prism.models.train import train
from prism.schemas.config import DataConfig, TrainingConfig, VAEConfig
from prism.schemas.results import EvalMetrics, ExperimentResult

_SYSTEM_PROMPT = """\
You are an ML experiment configuration assistant for the Prism VAE project.
Parse the user's training request and extract numeric configuration parameters.
Return a valid JSON object matching the TrainingRequest schema.
Use sensible defaults for any unspecified parameters.
Keep epochs small (<=20) unless the user asks for a longer run.
"""

_DEFAULT_DATA_DIR = Path(
    os.environ.get("PRISM_DATA_DIR", Path(__file__).parent.parent.parent / "_data" / "melodies" / "imported")
)


class TrainingRequest(BaseModel):
    """Structured config parsed from a natural-language training request."""

    latent_dim: int = Field(default=32, ge=2, description="Latent space dimension")
    hidden_dim: int = Field(default=128, ge=8, description="GRU hidden dimension")
    lr: float = Field(default=1e-3, gt=0, description="Learning rate")
    epochs: int = Field(default=10, ge=1, description="Training epochs")
    batch_size: int = Field(default=16, ge=1, description="Mini-batch size")
    kl_weight: float = Field(default=1.0, ge=0, description="KL-divergence weight")
    notes: str = Field(default="", description="Free-text experiment notes")


# ---------------------------------------------------------------------------
# Standalone tool functions — testable without an agent
# ---------------------------------------------------------------------------


def load_data(data_dir: Path) -> int:
    """Load melody JSONs from data_dir and return the count.

    Raises:
        FileNotFoundError: if data_dir does not exist.
        ValueError: if no melody files are found.
    """
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    melodies = load_melodies(data_dir)
    if not melodies:
        raise ValueError(f"No melody files found in {data_dir}")
    return len(melodies)


def train_vae(config: VAEConfig) -> ExperimentResult:
    """Train the VAE with the given config and return results."""
    return train(config)


def evaluate(result: ExperimentResult) -> dict[str, float]:
    """Extract key scalar metrics from an ExperimentResult."""
    best: EvalMetrics = result.metrics[result.best_epoch]
    return {
        "best_total_loss": best.total_loss,
        "best_recon_loss": best.reconstruction_loss,
        "best_kl_loss": best.kl_loss,
        "best_epoch": float(result.best_epoch),
    }


def visualise_latent(result: ExperimentResult, data_dir: Path, out_path: Path) -> str:
    """Encode corpus and write a 2-D latent scatter plot.

    Returns a human-readable status string. Skips silently if the viz module is
    not yet available (built in a parallel session).
    """
    try:
        from prism.viz.latent import encode_corpus, plot_latent_2d  # noqa: PLC0415
    except ImportError:
        return "viz module not available — skipping latent visualisation"

    from prism.data.dataset import MelodyDataset  # noqa: PLC0415
    from prism.models.vae import MelodyVAE  # noqa: PLC0415

    melodies = load_melodies(data_dir)
    data_cfg = DataConfig(data_dir=data_dir)
    dataset = MelodyDataset(melodies, data_cfg)
    from prism.models.train import _INPUT_DIM  # noqa: PLC0415

    model = MelodyVAE(input_dim=_INPUT_DIM, seq_len=data_cfg.max_seq_len, config=result.config)
    embeddings = encode_corpus(model, dataset)
    dummy_labels = np.zeros(len(embeddings), dtype=np.float32)
    plot_latent_2d(embeddings, labels=dummy_labels, dim_name="latent", out_path=out_path)
    return f"Saved latent plot to {out_path}"


# ---------------------------------------------------------------------------
# Agent + run_experiment
# ---------------------------------------------------------------------------


async def run_experiment(
    request: str,
    data_dir: Path | None = None,
    model: models.Model | None = None,
) -> ExperimentResult:
    """Parse a natural-language training request, train the VAE, return results.

    Args:
        request:  Natural-language description of the experiment.
        data_dir: Path to melody JSON files.  Defaults to data/melodies/.
        model:    pydantic-ai Model to use.  Defaults to the env-configured provider.

    Returns:
        A fully populated ExperimentResult with real training metrics.
    """
    _model = model or get_model()
    _data_dir = data_dir or _DEFAULT_DATA_DIR

    agent: Agent[None, TrainingRequest] = Agent(
        model=_model,
        output_type=TrainingRequest,
        system_prompt=_SYSTEM_PROMPT,
    )

    run_result = await agent.run(request)
    parsed: TrainingRequest = run_result.output

    config = VAEConfig(
        training=TrainingConfig(
            latent_dim=parsed.latent_dim,
            hidden_dim=parsed.hidden_dim,
            lr=parsed.lr,
            epochs=parsed.epochs,
            batch_size=parsed.batch_size,
            kl_weight=parsed.kl_weight,
        ),
        data=DataConfig(data_dir=_data_dir),
    )

    result = train_vae(config)
    if parsed.notes:
        result = result.model_copy(update={"notes": parsed.notes})
    return result

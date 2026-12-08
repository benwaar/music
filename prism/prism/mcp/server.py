"""FastMCP server exposing the Prism VAE pipeline.

Thin wrappers around existing prism modules — all tools return strings
(MCP tools return text). Resources expose corpus metadata and experiment history.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from fastmcp import FastMCP

from prism.agents.experiment_log import list_experiments, load_experiment
from prism.data.loader import load_melodies
from prism.strands.tools import cross_modal_map as _cross_modal_map
from prism.strands.tools import evaluate_model as _evaluate_model

if TYPE_CHECKING:
    from prism.mcp.memory import ExperimentMemory

_DEFAULT_DATA_DIR = Path(__file__).parent.parent.parent / "_data" / "melodies" / "imported"
_DEFAULT_EXPERIMENTS_DIR = Path(__file__).parent.parent.parent / "_data" / "experiments"
_DEFAULT_MEMORY_PATH = Path(__file__).parent.parent.parent / "_data" / "memory.json"

_memory: ExperimentMemory | None = None


def _get_memory() -> "ExperimentMemory":
    """Lazy-initialise the module-level ExperimentMemory, loading from disk if present."""
    global _memory  # noqa: PLW0603
    if _memory is None:
        from prism.mcp.memory import ExperimentMemory  # noqa: PLC0415

        if _DEFAULT_MEMORY_PATH.exists():
            _memory = ExperimentMemory.load(_DEFAULT_MEMORY_PATH)
        else:
            _memory = ExperimentMemory()
    return _memory


def create_server() -> FastMCP:
    """Build and return the Prism FastMCP server."""
    mcp = FastMCP("Prism ML Pipeline")

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @mcp.tool()
    def load_data(data_dir: str = "") -> str:
        """Load melody JSONs from data_dir and return a count summary.

        Uses the default imported-melodies directory when data_dir is empty.
        """
        path = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
        if not path.exists():
            return f"Error: directory not found: {path}"
        melodies = load_melodies(path)
        if not melodies:
            return f"No melody files found in {path}"
        return f"Loaded {len(melodies)} melodies from {path}"

    @mcp.tool()
    def train_vae(
        latent_dim: int = 32,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        epochs: int = 10,
        batch_size: int = 16,
        kl_weight: float = 1.0,
        data_dir: str = "",
    ) -> str:
        """Train the melody VAE and return a JSON result summary.

        Args:
            latent_dim:  Latent space dimension (try 8–64).
            hidden_dim:  GRU hidden dimension (try 32–256).
            lr:          Learning rate (try 1e-4 to 1e-2).
            epochs:      Number of training epochs.
            batch_size:  Mini-batch size.
            kl_weight:   KL-divergence weight (0.0 = pure reconstruction).
            data_dir:    Path to melody JSON directory. Uses default when empty.
        """
        from prism.models.train import train  # noqa: PLC0415
        from prism.schemas.config import DataConfig, TrainingConfig, VAEConfig  # noqa: PLC0415

        path = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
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
                data=DataConfig(data_dir=path),
            )
            result = train(config)
            best = result.metrics[result.best_epoch]
            summary = {
                "best_epoch": result.best_epoch,
                "best_loss": round(best.total_loss, 6),
                "recon_loss": round(best.reconstruction_loss, 6),
                "kl_loss": round(best.kl_loss, 6),
                "config": {
                    "latent_dim": latent_dim,
                    "hidden_dim": hidden_dim,
                    "lr": lr,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "kl_weight": kl_weight,
                },
            }
            return json.dumps(summary)
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"error": str(exc)})

    @mcp.tool()
    def evaluate(
        best_epoch: int,
        best_loss: float,
        recon_loss: float,
        kl_loss: float,
    ) -> str:
        """Format an evaluation summary from training metrics.

        Pass values returned by train_vae. Returns a human-readable description.
        """
        result = _evaluate_model(
            best_epoch=best_epoch,
            best_loss=best_loss,
            recon_loss=recon_loss,
            kl_loss=kl_loss,
        )
        return result.get("summary", json.dumps(result))

    @mcp.tool()
    def cross_modal_map(
        hue: float,
        saturation: float,
        brightness: float,
        motion: float,
        texture: float,
    ) -> str:
        """Describe the visual character implied by a set of VisualParams.

        All inputs are floats in [0, 1]. Returns a human-readable description
        of the colour mood, motion feel, and texture quality.
        """
        result = _cross_modal_map(
            hue=hue,
            saturation=saturation,
            brightness=brightness,
            motion=motion,
            texture=texture,
        )
        return result.get("description", json.dumps(result))

    @mcp.tool()
    def experiment_history(experiments_dir: str = "") -> str:
        """List past experiments as formatted text.

        Uses the default experiments directory when experiments_dir is empty.
        Returns a human-readable summary of all recorded experiments.
        """
        path = Path(experiments_dir) if experiments_dir else _DEFAULT_EXPERIMENTS_DIR
        logs = list_experiments(path)
        if not logs:
            return "No experiments recorded yet."

        lines: list[str] = [f"Experiment history ({len(logs)} runs):"]
        for log in logs:
            best_idx = log.result.best_epoch
            best_m = next(
                (m for m in log.result.metrics if m.epoch == best_idx),
                log.result.metrics[-1],
            )
            lines.append(
                f"  [{log.result.timestamp.strftime('%Y-%m-%d %H:%M')}] "
                f"id={log.experiment_id[:8]}... "
                f"latent={log.result.config.latent_dim} "
                f"hidden={log.result.config.hidden_dim} "
                f"lr={log.result.config.lr} "
                f"best_loss={best_m.total_loss:.4f} "
                f"(epoch {best_idx})"
            )
        return "\n".join(lines)

    @mcp.tool()
    def generate_melody(
        latent_dim: int = 32,
        hidden_dim: int = 128,
        data_dir: str = "",
    ) -> str:
        """Generate a melody from a random latent vector using the VAE decoder.

        Builds an untrained VAE, samples a random latent point, decodes it,
        and returns the note sequence as JSON. For demonstration — the model
        is randomly initialised unless a checkpoint is loaded first.

        Args:
            latent_dim:  Latent space dimension.
            hidden_dim:  GRU hidden dimension.
            data_dir:    Path to melody JSON directory (used to infer seq_len).
        """
        import torch  # noqa: PLC0415

        from prism.models.vae import MelodyVAE  # noqa: PLC0415
        from prism.schemas.config import DataConfig, TrainingConfig  # noqa: PLC0415

        path = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
        data_cfg = DataConfig(data_dir=path)
        training_cfg = TrainingConfig(latent_dim=latent_dim, hidden_dim=hidden_dim)

        try:
            from prism.models.train import _INPUT_DIM  # noqa: PLC0415
        except ImportError:
            _INPUT_DIM = 89  # default pitch vocab size

        try:
            model = MelodyVAE(
                input_dim=_INPUT_DIM,
                seq_len=data_cfg.max_seq_len,
                config=training_cfg,
            )
            model.eval()
            with torch.no_grad():
                z = torch.randn(1, latent_dim)
                # decode: model.decode returns (seq_len, vocab) logits or similar
                logits = model.decoder(z)  # (1, seq_len, input_dim)
                indices = logits.argmax(dim=-1).squeeze(0).tolist()

            return json.dumps({"note_indices": indices, "length": len(indices)})
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"error": str(exc)})

    @mcp.tool()
    def search_memory(query: str, top_k: int = 3) -> str:
        """Search experiment memory by semantic similarity.

        Returns the top_k most relevant past experiments for the given query.
        Each result includes experiment ID, config parameters, best loss, and
        similarity score.
        """
        mem = _get_memory()
        results = mem.search(query, top_k=top_k)
        if not results:
            return "No results — memory is empty or no experiments match the query."

        lines: list[str] = [f"Top {len(results)} experiment(s) matching '{query}':"]
        for log in results:
            cfg = log.result.config
            best_idx = log.result.best_epoch
            best_m = next(
                (m for m in log.result.metrics if m.epoch == best_idx),
                log.result.metrics[-1],
            )
            lines.append(
                f"  id={log.experiment_id} "
                f"latent={cfg.latent_dim} hidden={cfg.hidden_dim} "
                f"lr={cfg.lr} kl_weight={cfg.kl_weight} "
                f"best_loss={best_m.total_loss:.4f} (epoch {best_idx})"
            )
        return "\n".join(lines)

    @mcp.tool()
    def remember_experiment(experiment_id: str, experiments_dir: str = "") -> str:
        """Load an experiment from disk and add it to memory.

        Args:
            experiment_id:   ID of the experiment to remember (matches filename without .json).
            experiments_dir: Directory to search. Uses the default when empty.
        """
        path_dir = Path(experiments_dir) if experiments_dir else _DEFAULT_EXPERIMENTS_DIR
        json_path = path_dir / f"{experiment_id}.json"
        if not json_path.exists():
            return f"Error: experiment file not found: {json_path}"
        try:
            log = load_experiment(json_path)
        except Exception as exc:  # noqa: BLE001
            return f"Error loading experiment {experiment_id}: {exc}"
        mem = _get_memory()
        mem.add_to_memory(log)
        return f"Experiment {experiment_id} added to memory ({len(mem._store)} total)."  # noqa: SLF001

    # ------------------------------------------------------------------
    # Resources
    # ------------------------------------------------------------------

    @mcp.resource("resource://prism/corpus-info")
    def corpus_info() -> str:
        """Metadata about the melody corpus: count, formats, label vocab size."""
        path = _DEFAULT_DATA_DIR
        if not path.exists():
            return json.dumps({"error": f"Data directory not found: {path}", "count": 0})
        melodies = load_melodies(path)
        analysis_fields = ["mood", "style", "energy", "movement", "character", "imagery", "rhythm"]
        label_vocab: dict[str, set[str]] = {f: set() for f in analysis_fields}
        for m in melodies:
            for field in analysis_fields:
                val = getattr(m.analysis, field, None)
                if val is not None:
                    label_vocab[field].add(val)
        vocab_sizes = {f: len(v) for f, v in label_vocab.items()}
        total_vocab = sum(vocab_sizes.values())
        return json.dumps(
            {
                "count": len(melodies),
                "format": "JSON melody files",
                "analysis_fields": analysis_fields,
                "label_vocab_size": total_vocab,
                "per_field_vocab": vocab_sizes,
                "data_dir": str(path),
            }
        )

    @mcp.resource("resource://prism/experiment-history")
    def experiment_history_resource() -> str:
        """Latest experiment results summary."""
        path = _DEFAULT_EXPERIMENTS_DIR
        logs = list_experiments(path)
        if not logs:
            return json.dumps({"count": 0, "experiments": []})

        summaries = []
        for log in logs[:10]:  # most recent 10
            best_idx = log.result.best_epoch
            best_m = next(
                (m for m in log.result.metrics if m.epoch == best_idx),
                log.result.metrics[-1],
            )
            summaries.append(
                {
                    "experiment_id": log.experiment_id,
                    "timestamp": log.result.timestamp.isoformat(),
                    "latent_dim": log.result.config.latent_dim,
                    "hidden_dim": log.result.config.hidden_dim,
                    "lr": log.result.config.lr,
                    "best_epoch": best_idx,
                    "best_total_loss": round(best_m.total_loss, 6),
                    "notes": log.result.notes,
                }
            )
        return json.dumps({"count": len(logs), "experiments": summaries})

    return mcp

"""RAG memory module — sentence-transformer embeddings + numpy cosine similarity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from prism.agents.experiment_log import ExperimentLog

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def format_experiment_text(log: ExperimentLog) -> str:
    """Convert an ExperimentLog to a searchable text representation."""
    cfg = log.result.config
    best_epoch = log.result.best_epoch
    best_metrics = next(
        (m for m in log.result.metrics if m.epoch == best_epoch),
        log.result.metrics[-1] if log.result.metrics else None,
    )
    best_loss = best_metrics.total_loss if best_metrics else 0.0
    parts = [
        f"latent_dim={cfg.latent_dim}",
        f"hidden_dim={cfg.hidden_dim}",
        f"lr={cfg.lr}",
        f"epochs={cfg.epochs}",
        f"batch_size={cfg.batch_size}",
        f"kl_weight={cfg.kl_weight}",
        f"best_loss={best_loss:.4f}",
    ]
    if log.result.notes:
        parts.append(f"notes={log.result.notes}")
    return " ".join(parts)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


class ExperimentMemory:
    """Lightweight RAG memory: sentence-transformer embeddings over ExperimentLogs."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._model_name = model_name
        self._model: SentenceTransformer | None = None
        self._store: list[tuple[np.ndarray, ExperimentLog]] = []

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # noqa: PLC0415

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def _embed(self, text: str) -> np.ndarray:
        return self._get_model().encode(text, convert_to_numpy=True)  # type: ignore[return-value]

    def add_to_memory(self, log: ExperimentLog) -> None:
        """Embed experiment text and store vector + log pair."""
        text = format_experiment_text(log)
        vec = self._embed(text)
        self._store.append((vec, log))

    def search(self, query: str, top_k: int = 3) -> list[ExperimentLog]:
        """Return top_k most similar experiments by cosine similarity."""
        if not self._store:
            return []
        query_vec = self._embed(query)
        scored = [
            (_cosine_similarity(query_vec, vec), log) for vec, log in self._store
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [log for _, log in scored[:top_k]]

    def save(self, path: Path) -> None:
        """Persist memory store to JSON (embeddings as lists, logs as dicts)."""
        payload = [
            {"embedding": vec.tolist(), "log": json.loads(log.model_dump_json())}
            for vec, log in self._store
        ]
        path.write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: Path, model_name: str = "all-MiniLM-L6-v2") -> ExperimentMemory:
        """Load a persisted memory store from JSON."""
        mem = cls(model_name=model_name)
        raw = json.loads(path.read_text())
        for item in raw:
            vec = np.array(item["embedding"], dtype=np.float32)
            log = ExperimentLog.model_validate(item["log"])
            mem._store.append((vec, log))
        return mem

"""Regex fallback for structured extraction when LLM output is not valid JSON.

Used for local Ollama models that may not reliably produce tool-call JSON.
Extracts TrainingRequest fields from free-form text.
"""

import re

from prism.agents.experiment import TrainingRequest


def _find_int(pattern: str, text: str, default: int) -> int:
    """Return first non-None captured group as int, or default."""
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        for group in match.groups():
            if group is not None:
                try:
                    return int(group)
                except ValueError:
                    pass
    return default


def _find_float(pattern: str, text: str, default: float) -> float:
    """Return first non-None captured group as float, or default."""
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        for group in match.groups():
            if group is not None:
                try:
                    return float(group)
                except ValueError:
                    pass
    return default


def extract_training_request(text: str) -> TrainingRequest:
    """Extract TrainingRequest fields from free-form LLM text.

    Patterns handle natural language like:
    - "train for 50 epochs" / "epochs: 50" / "50 epochs"
    - "latent dim 64" / "latent_dim: 64" / "latent dimension of 64"
    - "learning rate 0.001" / "lr=1e-3"
    - "batch size 32"
    - "hidden dim 256"
    - "kl weight 0.5"
    """
    defaults = TrainingRequest()

    # Epoch: "50 epochs" or "epochs: 50" or "epochs=50"
    epochs = _find_int(
        r"(\d+)\s+epoch|epoch[s]?\s*[=:\s]+(\d+)",
        text,
        defaults.epochs,
    )

    # Latent dim: "latent dim 64" / "latent_dim: 64" / "latent dimension of 64"
    latent_dim = _find_int(
        r"latent[_\s-]?dim(?:ension)?s?\s+(?:of\s+)?(\d+)|latent[_\s-]?dim(?:ension)?s?\s*[=:]\s*(\d+)",
        text,
        defaults.latent_dim,
    )

    # Hidden dim: "hidden dim 256" / "hidden_dim: 256"
    hidden_dim = _find_int(
        r"hidden[_\s-]?dim(?:ension)?s?\s*[=:\s]+(\d+)",
        text,
        defaults.hidden_dim,
    )

    # Batch size: "batch size 32" / "batch_size: 32"
    batch_size = _find_int(
        r"batch[_\s-]?size\s*[=:\s]+(\d+)",
        text,
        defaults.batch_size,
    )

    # Learning rate: "learning rate 0.001" / "lr=1e-3"
    lr = _find_float(
        r"(?:learning[_\s-]?rate|lr)\s*[=:\s]+([\d.e+\-]+)",
        text,
        defaults.lr,
    )

    # KL weight: "kl weight 0.5" / "kl_weight: 0.5"
    kl_weight = _find_float(
        r"kl[_\s-]?weight\s*[=:\s]+([\d.e+\-]+)",
        text,
        defaults.kl_weight,
    )

    # Notes: "notes: some text"
    notes_match = re.search(r"notes?\s*[=:]\s*[\"']?([^\"'\n]+)[\"']?", text, re.IGNORECASE)
    notes = notes_match.group(1).strip() if notes_match else defaults.notes

    return TrainingRequest(
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        lr=lr,
        epochs=epochs,
        batch_size=batch_size,
        kl_weight=kl_weight,
        notes=notes,
    )


# Phase 1 — Schema-Driven Data Pipelines

## Why validate before you train?

ML pipelines fail in two ways: **loud** (crash on bad data) and **quiet** (train on garbage, get garbage out). Pydantic schemas make failures loud and early — before data ever reaches a tensor.

A schema defines what valid data looks like as a Python class:

```python
class Note(BaseModel):
    note: str   # "C4", "F#4", "Bb5", or "Rest"
    beats: float  # > 0
```

Feed it a JSON melody file and either you get a validated object or a `ValidationError` explaining exactly what's wrong. No silent corruption.

---

## Three layers of validation

Prism validates melody data at three levels, each catching a different class of error:

| Layer | What it checks | Example rejection |
|-------|---------------|-------------------|
| **Field validators** | Individual values in range | `beats: -1` → "beats must be > 0" |
| **Model validators** | Cross-field constraints | All 7 analysis fields `None` → "at least one required" |
| **Schema composition** | Nested structure | `Melody.notes` has < 2 items → rejected |

**Field validators** use `@field_validator` — a decorated classmethod that runs on a single field:

```python
@field_validator("note")
@classmethod
def validate_note(cls, v: str) -> str:
    if v != "Rest" and not _PITCH_RE.match(v):
        raise ValueError(f"invalid note: {v!r}")
    return v
```

The regex `^[A-G][#b]?[3-6]$` accepts standard pitch names (C3 through B6) with optional sharp/flat. Anything else is rejected with a message that says what went wrong.

**Model validators** use `@model_validator(mode="after")` — they run after all fields are set, so they can check relationships between fields:

```python
@model_validator(mode="after")
def at_least_one_field(self) -> "Analysis":
    values = [self.mood, self.style, self.energy, ...]
    if all(v is None for v in values):
        raise ValueError("at least one analysis field must be non-None")
    return self
```

This catches the case where every analysis dimension is missing — structurally valid JSON that's semantically empty.

---

## Config as schema

Training configuration uses the same pattern. `DataConfig` and `TrainingConfig` are pydantic models with defaults:

```python
class TrainingConfig(BaseModel):
    latent_dim: int = 32
    hidden_dim: int = 128
    lr: float = 1e-3
    epochs: int = 50
    batch_size: int = 16
    kl_weight: float = 1.0
```

This gives you:
- **Documentation** — the fields and defaults are the spec
- **Serialisation** — `config.model_dump_json()` / `TrainingConfig.model_validate_json(s)` for free
- **Type safety** — mypy catches `config.lerning_rate` before runtime does

`ExperimentResult` wraps a `TrainingConfig` + a list of `EvalMetrics` + metadata. The full experiment history round-trips through JSON, so results from previous runs are always loadable.

---

## The pipeline contract

The data pipeline has a clear flow, with pydantic as the boundary between stages:

```
JSON files  →  Melody (pydantic)  →  Tensors (PyTorch)  →  Dataset
```

Everything to the left of `Melody` is unvalidated external data. Everything to the right is guaranteed to have passed the schema. The encoder never needs to check for invalid pitches — that's the schema's job.

This is the same pattern as any input boundary: validate once at entry, trust downstream. The schema is the contract between "data loading" and "ML pipeline".

---

## Key takeaways

- **Pydantic models are contracts between pipeline stages.** Define the shape, let the library enforce it. Downstream code trusts the validated object.
- **Validate at the boundary, not everywhere.** The encoder assumes valid pitches because the schema already rejected invalid ones.
- **Config-as-schema makes experiments reproducible.** `TrainingConfig` serialises to JSON, so every run records exactly what hyperparameters produced it.
- **Three validation levels** — field (individual values), model (cross-field), composition (nested structure) — catch different classes of error.

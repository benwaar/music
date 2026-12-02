from pathlib import Path
from pydantic import BaseModel, field_validator


class DataConfig(BaseModel):
    data_dir: Path
    max_seq_len: int = 128
    train_ratio: float = 0.8
    seed: int = 42

    @field_validator("train_ratio")
    @classmethod
    def validate_train_ratio(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError("train_ratio must be between 0.0 and 1.0")
        return v


class TrainingConfig(BaseModel):
    latent_dim: int = 32
    hidden_dim: int = 128
    lr: float = 1e-3
    epochs: int = 50
    batch_size: int = 16
    kl_weight: float = 1.0


class VAEConfig(BaseModel):
    """Combined config for a full VAE training run."""

    training: TrainingConfig = TrainingConfig()
    data: DataConfig


class AugmentConfig(BaseModel):
    seed: int = 42
    augmentations_per_melody: int = 3
    max_transpose: int = 5  # semitones each direction
    max_tempo_factor: float = 1.2  # beats scaled by [1/factor, factor]

    @field_validator("max_transpose")
    @classmethod
    def validate_max_transpose(cls, v: int) -> int:
        if v < 0:
            raise ValueError("max_transpose must be >= 0")
        return v

    @field_validator("max_tempo_factor")
    @classmethod
    def validate_max_tempo_factor(cls, v: float) -> float:
        if v <= 1.0:
            raise ValueError("max_tempo_factor must be > 1.0")
        return v

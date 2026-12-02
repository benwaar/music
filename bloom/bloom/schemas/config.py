"""Pydantic v2 config schemas for GAN training."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field, field_validator


class GANConfig(BaseModel):
    """Configuration for vanilla GAN training.

    Attributes:
        lr: Learning rate for both generator and discriminator Adam optimisers.
        batch_size: Samples per training batch.
        latent_dim: Dimensionality of the generator's input noise vector.
        epochs: Total training epochs.
        device: PyTorch device string (e.g. "mps", "cpu", "cuda").
        checkpoint_dir: Directory for saving/loading checkpoint files.
        data_dir: Root directory containing chip-type subdirectories + metadata.json.
        num_workers: DataLoader worker processes.
        save_every: Save checkpoint every N epochs.
        sample_every: Generate sample spectrograms every N epochs.
        n_samples: Number of samples to generate each sample step.
    """

    lr: float = Field(default=2e-4, gt=0.0, description="Adam learning rate")
    batch_size: int = Field(default=32, gt=0, description="Batch size")
    latent_dim: int = Field(default=100, gt=0, description="Latent vector dimension")
    epochs: int = Field(default=50, gt=0, description="Training epochs")
    device: str = Field(default="cpu", description="PyTorch device")
    checkpoint_dir: Path = Field(
        default=Path("checkpoints"), description="Checkpoint directory"
    )
    data_dir: Path = Field(
        default=Path("_data/segments"), description="Spectrogram data root"
    )
    num_workers: int = Field(default=4, ge=0, description="DataLoader workers")
    save_every: int = Field(default=5, gt=0, description="Save checkpoint every N epochs")
    sample_every: int = Field(default=10, gt=0, description="Generate samples every N epochs")
    n_samples: int = Field(default=4, gt=0, description="Samples to generate per step")

    @field_validator("device")
    @classmethod
    def validate_device(cls, v: str) -> str:
        allowed = {"cpu", "cuda", "mps"}
        # Allow cuda:0, cuda:1, etc.
        base = v.split(":")[0]
        if base not in allowed:
            raise ValueError(f"device must be one of {allowed}, got '{v}'")
        return v


class Pix2PixConfig(BaseModel):
    """Configuration for pix2pix paired spectrogram translation training.

    Attributes:
        lr: Learning rate for both generator and discriminator Adam optimisers.
        batch_size: Samples per training batch. Pix2pix paper uses 1.
        epochs: Total training epochs.
        device: PyTorch device string (e.g. "mps", "cpu", "cuda").
        lambda_l1: Weight for L1 reconstruction loss (default 100 from paper).
        checkpoint_dir: Directory for saving/loading checkpoint files.
        data_dir: Root directory containing paired chip-type subdirs and
                  metadata_paired.json.
        source_chip: Name of the source chip type (e.g. "sid").
        target_chip: Name of the target chip type (e.g. "mod").
        num_workers: DataLoader worker processes.
        save_every: Save checkpoint every N epochs.
        sample_every: Generate sample pairs every N epochs.
        n_samples: Number of (source, translated) pairs to save per step.
    """

    lr: float = Field(default=2e-4, gt=0.0, description="Adam learning rate")
    batch_size: int = Field(default=1, gt=0, description="Batch size")
    epochs: int = Field(default=50, gt=0, description="Training epochs")
    device: str = Field(default="cpu", description="PyTorch device")
    lambda_l1: float = Field(
        default=100.0, gt=0.0, description="L1 reconstruction loss weight"
    )
    checkpoint_dir: Path = Field(
        default=Path("checkpoints/pix2pix"), description="Checkpoint directory"
    )
    data_dir: Path = Field(
        default=Path("data/paired_spectrograms"),
        description="Paired spectrogram data root",
    )
    source_chip: str = Field(default="sid", description="Source chip type")
    target_chip: str = Field(default="mod", description="Target chip type")
    num_workers: int = Field(default=4, ge=0, description="DataLoader workers")
    save_every: int = Field(default=5, gt=0, description="Save checkpoint every N epochs")
    sample_every: int = Field(
        default=10, gt=0, description="Generate samples every N epochs"
    )
    n_samples: int = Field(default=4, gt=0, description="Sample pairs to save per step")

    @field_validator("device")
    @classmethod
    def validate_device(cls, v: str) -> str:
        allowed = {"cpu", "cuda", "mps"}
        base = v.split(":")[0]
        if base not in allowed:
            raise ValueError(f"device must be one of {allowed}, got '{v}'")
        return v


class CycleGANConfig(BaseModel):
    """Configuration for CycleGAN training (unpaired chip-type translation).

    Attributes:
        lr: Initial learning rate for Adam optimisers (all four networks).
        beta1: Adam β₁ — lower than default (0.5) for GAN stability.
        batch_size: Samples per training batch.
        epochs: Total training epochs.
        decay_epoch: Epoch from which LR linearly decays to 0.
        lambda_cycle: Weight for cycle consistency loss (L1). Paper uses 10.
        lambda_identity: Weight for identity loss (L1). Paper uses 5 (0.5 ×
            lambda_cycle). Set to 0.0 to disable.
        n_residual: Number of ResNet residual blocks in each generator.
        device: PyTorch device string.
        checkpoint_dir: Directory for checkpoint files.
        data_dir: Root directory for spectrogram data.
        num_workers: DataLoader worker processes.
        save_every: Save checkpoint every N epochs.
        sample_every: Generate samples every N epochs.
        n_samples: Samples to generate per step.
        chip_a: Chip type for domain A (e.g. "sid").
        chip_b: Chip type for domain B (e.g. "mod").
    """

    lr: float = Field(default=2e-4, gt=0.0, description="Adam learning rate")
    beta1: float = Field(default=0.5, ge=0.0, le=1.0, description="Adam β₁")
    batch_size: int = Field(default=4, gt=0, description="Batch size")
    epochs: int = Field(default=200, gt=0, description="Training epochs")
    decay_epoch: int = Field(default=100, gt=0,
                             description="Epoch from which LR decays linearly")
    lambda_cycle: float = Field(default=10.0, ge=0.0,
                                description="Cycle consistency loss weight")
    lambda_identity: float = Field(default=5.0, ge=0.0,
                                   description="Identity loss weight (0=disabled)")
    n_residual: int = Field(default=9, gt=0,
                            description="Residual blocks per generator")
    device: str = Field(default="cpu", description="PyTorch device")
    checkpoint_dir: Path = Field(
        default=Path("checkpoints/cyclegan"), description="Checkpoint directory"
    )
    data_dir: Path = Field(
        default=Path("_data/segments"), description="Spectrogram data root"
    )
    num_workers: int = Field(default=4, ge=0, description="DataLoader workers")
    save_every: int = Field(default=10, gt=0,
                            description="Save checkpoint every N epochs")
    sample_every: int = Field(default=10, gt=0,
                              description="Generate samples every N epochs")
    n_samples: int = Field(default=4, gt=0,
                           description="Samples to generate per step")
    chip_a: str = Field(default="sid", description="Domain A chip type")
    chip_b: str = Field(default="mod", description="Domain B chip type")

    @field_validator("device")
    @classmethod
    def validate_device(cls, v: str) -> str:
        allowed = {"cpu", "cuda", "mps"}
        base = v.split(":")[0]
        if base not in allowed:
            raise ValueError(f"device must be one of {allowed}, got '{v}'")
        return v


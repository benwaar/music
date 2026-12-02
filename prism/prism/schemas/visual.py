from pydantic import BaseModel, Field


class VisualParams(BaseModel):
    """Visual mapping for a melody — 5 continuous parameters."""

    hue: float = Field(..., ge=0.0, le=360.0, description="Tonal colour: major=warm (0–60), minor=cool (200–280)")
    saturation: float = Field(..., ge=0.0, le=1.0, description="Maps to energy")
    brightness: float = Field(..., ge=0.0, le=1.0, description="Maps to register/density")
    motion: float = Field(..., ge=0.0, le=1.0, description="Maps to tempo and rhythmic movement")
    texture: float = Field(..., ge=0.0, le=1.0, description="Maps to legato vs staccato, harmonic complexity")


class CrossModalConfig(BaseModel):
    """Training config for the cross-modal head (latent → visual)."""

    hidden_dims: list[int] = Field(default_factory=lambda: [64, 32], description="MLP hidden layer sizes")
    learning_rate: float = Field(default=1e-3, gt=0.0, description="Optimiser learning rate")
    epochs: int = Field(default=100, gt=0, description="Training epochs")
    latent_dim: int = Field(default=32, gt=0, description="Must match VAE latent dim")
    visual_dim: int = Field(default=5, gt=0, description="Number of visual output parameters")

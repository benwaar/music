from datetime import datetime
from pydantic import BaseModel
from prism.schemas.config import DataConfig, TrainingConfig


class EvalMetrics(BaseModel):
    reconstruction_loss: float
    kl_loss: float
    total_loss: float
    epoch: int


class ExperimentResult(BaseModel):
    config: TrainingConfig
    data_config: DataConfig | None = None
    metrics: list[EvalMetrics]
    best_epoch: int
    timestamp: datetime
    notes: str = ""

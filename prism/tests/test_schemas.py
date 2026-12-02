from datetime import datetime, timezone
import pytest
from pydantic import ValidationError
from prism.schemas import Note, Analysis, Melody, TrainingConfig, EvalMetrics, ExperimentResult


def make_notes(n: int = 3) -> list[dict]:
    return [{"note": "G4", "beats": 1.0}] * n


def make_melody(**overrides) -> dict:
    base: dict = {
        "title": "Test",
        "tempo": 80,
        "analysis": {"mood": "serene"},
        "notes": make_notes(3),
    }
    base.update(overrides)
    return base


def test_valid_melody_parses() -> None:
    m = Melody.model_validate(make_melody())
    assert m.title == "Test"
    assert m.tempo == 80
    assert m.analysis.mood == "serene"
    assert len(m.notes) == 3


def test_invalid_pitch_raises() -> None:
    data = make_melody(notes=[{"note": "Z9", "beats": 1.0}, {"note": "G4", "beats": 1.0}])
    with pytest.raises(ValidationError):
        Melody.model_validate(data)


def test_empty_notes_raises() -> None:
    with pytest.raises(ValidationError):
        Melody.model_validate(make_melody(notes=[]))


def test_single_note_raises() -> None:
    with pytest.raises(ValidationError):
        Melody.model_validate(make_melody(notes=make_notes(1)))


def test_tempo_too_high_raises() -> None:
    with pytest.raises(ValidationError):
        Melody.model_validate(make_melody(tempo=301))


def test_tempo_too_low_raises() -> None:
    with pytest.raises(ValidationError):
        Melody.model_validate(make_melody(tempo=39))


def test_tempo_at_boundaries_ok() -> None:
    Melody.model_validate(make_melody(tempo=40))
    Melody.model_validate(make_melody(tempo=300))


def test_analysis_all_none_raises() -> None:
    with pytest.raises(ValidationError):
        Analysis.model_validate({})


def test_training_config_defaults() -> None:
    cfg = TrainingConfig()
    assert cfg.latent_dim == 32
    assert cfg.hidden_dim == 128
    assert cfg.lr == pytest.approx(1e-3)
    assert cfg.epochs == 50
    assert cfg.batch_size == 16
    assert cfg.kl_weight == pytest.approx(1.0)


def test_experiment_result_round_trips_json() -> None:
    result = ExperimentResult(
        config=TrainingConfig(),
        metrics=[EvalMetrics(reconstruction_loss=0.5, kl_loss=0.1, total_loss=0.6, epoch=1)],
        best_epoch=1,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        notes="baseline run",
    )
    json_str = result.model_dump_json()
    restored = ExperimentResult.model_validate_json(json_str)
    assert restored.best_epoch == result.best_epoch
    assert restored.config.latent_dim == result.config.latent_dim
    assert restored.metrics[0].total_loss == pytest.approx(0.6)
    assert restored.notes == "baseline run"


def test_rest_note_valid() -> None:
    n = Note(note="Rest", beats=2.0)
    assert n.note == "Rest"


def test_beats_zero_raises() -> None:
    with pytest.raises(ValidationError):
        Note(note="C4", beats=0.0)

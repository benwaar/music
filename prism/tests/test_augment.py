"""Tests for prism/data/augment.py."""
import pytest

from prism.data.augment import transpose, tempo_scale, augment_dataset
from prism.schemas.config import AugmentConfig
from prism.schemas.melody import Analysis, Melody, Note


def _melody(*notes: tuple[str, float], tempo: int = 120) -> Melody:
    return Melody(
        title="Test",
        tempo=tempo,
        analysis=Analysis(mood="calm"),
        notes=[Note(note=n, beats=b) for n, b in notes],
    )


# --- transpose ---

def test_transpose_c4_up_two_gives_d4() -> None:
    m = _melody(("C4", 1.0), ("E4", 1.0))
    result = transpose(m, 2)
    assert result.notes[0].note == "D4"


def test_transpose_respects_rest() -> None:
    m = _melody(("Rest", 1.0), ("C4", 1.0))
    result = transpose(m, 5)
    assert result.notes[0].note == "Rest"


def test_transpose_clamps_at_top() -> None:
    # B6 is MIDI 83; shifting up should stay at B6
    m = _melody(("B6", 1.0), ("A6", 1.0))
    result = transpose(m, 10)
    assert result.notes[0].note == "B6"


def test_transpose_clamps_at_bottom() -> None:
    m = _melody(("C3", 1.0), ("D3", 1.0))
    result = transpose(m, -10)
    assert result.notes[0].note == "C3"


def test_transpose_preserves_beats() -> None:
    m = _melody(("C4", 2.5), ("G4", 0.5))
    result = transpose(m, 3)
    assert [n.beats for n in result.notes] == [2.5, 0.5]


def test_transpose_zero_is_identity_notes() -> None:
    m = _melody(("C4", 1.0), ("G4", 1.0))
    result = transpose(m, 0)
    assert [n.note for n in result.notes] == ["C4", "G4"]


# --- tempo_scale ---

def test_tempo_scale_preserves_note_count() -> None:
    m = _melody(("C4", 1.0), ("D4", 1.0), ("E4", 1.0))
    result = tempo_scale(m, 1.5)
    assert len(result.notes) == 3


def test_tempo_scale_doubles_beats() -> None:
    m = _melody(("C4", 1.0), ("D4", 2.0))
    result = tempo_scale(m, 2.0)
    assert result.notes[0].beats == pytest.approx(2.0)
    assert result.notes[1].beats == pytest.approx(4.0)


def test_tempo_scale_adjusts_tempo_inversely() -> None:
    m = _melody(("C4", 1.0), ("D4", 1.0), tempo=120)
    result = tempo_scale(m, 2.0)
    assert result.tempo == 60


def test_tempo_scale_clamps_tempo_min() -> None:
    m = _melody(("C4", 1.0), ("D4", 1.0), tempo=40)
    result = tempo_scale(m, 10.0)  # would give 4 — clamp to 40
    assert result.tempo == 40


def test_tempo_scale_clamps_tempo_max() -> None:
    m = _melody(("C4", 1.0), ("D4", 1.0), tempo=300)
    result = tempo_scale(m, 0.1)  # would give 3000 — clamp to 300
    assert result.tempo == 300


# --- augment_dataset ---

def test_augmented_dataset_larger_than_input() -> None:
    melodies = [
        _melody(("C4", 1.0), ("D4", 1.0)),
        _melody(("G4", 1.0), ("A4", 1.0)),
    ]
    config = AugmentConfig(augmentations_per_melody=3)
    result = augment_dataset(melodies, config)
    assert len(result) > len(melodies)


def test_augmented_dataset_includes_originals() -> None:
    melodies = [_melody(("C4", 1.0), ("E4", 1.0))]
    config = AugmentConfig(augmentations_per_melody=2)
    result = augment_dataset(melodies, config)
    assert result[0] is melodies[0]


def test_augmented_dataset_exact_count() -> None:
    melodies = [_melody(("C4", 1.0), ("D4", 1.0))] * 3
    config = AugmentConfig(augmentations_per_melody=4)
    result = augment_dataset(melodies, config)
    # 3 originals + 3*4 augmented
    assert len(result) == 3 + 3 * 4


def test_augment_deterministic_with_seed() -> None:
    melodies = [_melody(("C4", 1.0), ("D4", 1.0))]
    config = AugmentConfig(seed=99)
    r1 = augment_dataset(melodies, config)
    r2 = augment_dataset(melodies, config)
    assert [n.note for n in r1[1].notes] == [n.note for n in r2[1].notes]

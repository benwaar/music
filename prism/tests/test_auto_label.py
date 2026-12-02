"""Tests for prism.data.auto_label — perceptual label derivation from features."""

import pytest

from prism.data.auto_label import auto_label, label_corpus
from prism.schemas.melody import Analysis, Melody, Note

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_melody(notes: list[tuple[str, float]], tempo: int = 120) -> Melody:
    return Melody(
        title="test",
        tempo=tempo,
        analysis=Analysis(mood="unknown"),
        notes=[Note(note=n, beats=b) for n, b in notes],
    )


# C major scale — stepwise, tonal, major key
C_MAJOR_SCALE = _make_melody([
    ("C4", 1.0), ("D4", 1.0), ("E4", 1.0), ("F4", 1.0),
    ("G4", 1.0), ("A4", 1.0), ("B4", 1.0), ("C5", 1.0),
])

# A minor with large leaps — A3→F4 (m6), F4→A3, repeated
A_MINOR_LEAPS = _make_melody([
    ("A3", 1.0), ("F4", 1.0), ("A3", 1.0), ("F4", 1.0),
    ("E4", 1.0), ("A3", 1.0), ("C4", 1.0), ("E4", 1.0),
])


# ---------------------------------------------------------------------------
# C major scale tests
# ---------------------------------------------------------------------------


def test_c_major_mood_is_bright() -> None:
    labelled = auto_label(C_MAJOR_SCALE)
    assert labelled.analysis.mood == "bright"


def test_c_major_movement_is_flowing() -> None:
    labelled = auto_label(C_MAJOR_SCALE)
    assert labelled.analysis.movement == "flowing"


# ---------------------------------------------------------------------------
# Minor key with leaps tests
# ---------------------------------------------------------------------------


def test_minor_leaps_mood_is_melancholic_or_tense() -> None:
    labelled = auto_label(A_MINOR_LEAPS)
    assert labelled.analysis.mood in {"melancholic", "tense"}


def test_minor_leaps_movement_is_angular() -> None:
    labelled = auto_label(A_MINOR_LEAPS)
    assert labelled.analysis.movement == "angular"


# ---------------------------------------------------------------------------
# auto_label completeness
# ---------------------------------------------------------------------------


def test_auto_label_returns_melody() -> None:
    labelled = auto_label(C_MAJOR_SCALE)
    assert isinstance(labelled, Melody)


def test_auto_label_analysis_fields_set_except_style() -> None:
    labelled = auto_label(C_MAJOR_SCALE)
    a = labelled.analysis
    assert a.mood is not None
    assert a.energy is not None
    assert a.movement is not None
    assert a.character is not None
    assert a.imagery is not None
    assert a.rhythm is not None
    assert a.style is None


def test_auto_label_does_not_mutate_original() -> None:
    original_mood = C_MAJOR_SCALE.analysis.mood
    auto_label(C_MAJOR_SCALE)
    assert C_MAJOR_SCALE.analysis.mood == original_mood


def test_auto_label_valid_label_values() -> None:
    labelled = auto_label(C_MAJOR_SCALE)
    a = labelled.analysis
    assert a.mood in {"bright", "wistful", "melancholic", "tense"}
    assert a.energy in {"high", "medium", "low"}
    assert a.movement in {"flowing", "moderate", "angular"}
    assert a.character in {"structured", "mixed", "experimental"}
    assert a.imagery in {"expansive", "ethereal", "grounded", "open"}
    assert a.rhythm in {"steady", "moderate", "syncopated"}


# ---------------------------------------------------------------------------
# label_corpus
# ---------------------------------------------------------------------------


def test_label_corpus_processes_multiple_melodies(tmp_path: pytest.TempPathFactory) -> None:
    import json

    titles = ["c_major", "a_minor_leaps"]
    base_melodies = [C_MAJOR_SCALE, A_MINOR_LEAPS]
    melodies = [m.model_copy(update={"title": t}) for m, t in zip(base_melodies, titles)]
    for m in melodies:
        (tmp_path / f"{m.title}.json").write_text(m.model_dump_json())

    labelled = label_corpus(tmp_path)
    assert len(labelled) == len(melodies)
    for m in labelled:
        assert m.analysis.mood is not None


def test_label_corpus_returns_melodies(tmp_path: pytest.TempPathFactory) -> None:
    (tmp_path / "c_major.json").write_text(C_MAJOR_SCALE.model_dump_json())
    labelled = label_corpus(tmp_path)
    assert len(labelled) == 1
    assert isinstance(labelled[0], Melody)

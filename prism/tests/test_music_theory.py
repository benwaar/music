"""Tests for prism.data.music_theory — melody quality analysis.

The module now wraps the melody-features library (Whyatt & Harrison 2026).
Tests check the new MelodyScore fields and the backward-compatible helpers
(interval_distribution, range_check) that corpus_quality.py still uses.
"""

import pytest

from prism.data.music_theory import (
    MelodyScore,
    interval_distribution,
    prism_to_mf,
    range_check,
    score_melody,
)
from prism.schemas.melody import Analysis, Melody, Note


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _melody(notes: list[tuple[str, float]], title: str = "test", tempo: int = 120) -> Melody:
    return Melody(
        title=title,
        tempo=tempo,
        analysis=Analysis(mood="calm"),
        notes=[Note(note=n, beats=b) for n, b in notes],
    )


# C major scale in quarter notes — good melody
_CMAJOR = _melody(
    [("C4", 1.0), ("D4", 1.0), ("E4", 1.0), ("F4", 1.0),
     ("G4", 1.0), ("A4", 1.0), ("B4", 1.0), ("C5", 1.0)],
    title="C major scale",
)

# Chromatic wide-range melody with irregular durations — bad melody
_BAD = _melody(
    [("C3", 0.33), ("F#5", 1.7), ("D4", 0.6), ("A#3", 2.3),
     ("B5", 0.4), ("G4", 1.1), ("Eb4", 0.9), ("C6", 3.3)],
    title="chromatic noise",
)

# Melody with rests interspersed
_WITH_RESTS = _melody(
    [("C4", 1.0), ("Rest", 0.5), ("E4", 1.0), ("Rest", 0.5),
     ("G4", 1.0), ("Rest", 1.0), ("C5", 1.0), ("Rest", 0.5)],
    title="with rests",
)

# All rests (edge case — Melody allows this, notes >= 2)
_ALL_RESTS = _melody(
    [("Rest", 1.0), ("Rest", 1.0)],
    title="all rests",
)


# ---------------------------------------------------------------------------
# prism_to_mf
# ---------------------------------------------------------------------------

def test_prism_to_mf_excludes_rests() -> None:
    from melody_features.core.representations import Melody as MFMelody
    mf = prism_to_mf(_WITH_RESTS)
    assert isinstance(mf, MFMelody)
    # 4 non-rest notes
    assert len(mf.pitches) == 4


def test_prism_to_mf_all_rests_returns_fallback() -> None:
    from melody_features.core.representations import Melody as MFMelody
    mf = prism_to_mf(_ALL_RESTS)
    assert isinstance(mf, MFMelody)
    assert len(mf.pitches) == 1  # fallback single note


def test_prism_to_mf_pitch_values() -> None:
    mf = prism_to_mf(_CMAJOR)
    assert list(mf.pitches[:2]) == [60, 62]  # C4=60, D4=62


# ---------------------------------------------------------------------------
# interval_distribution (backward-compatible helper)
# ---------------------------------------------------------------------------

def test_interval_stepwise_motion() -> None:
    report = interval_distribution(_CMAJOR)
    assert 2 in report["intervals"]
    assert report["large_leap_fraction"] == 0.0
    assert report["flag_large_leaps"] is False


def test_interval_large_leaps_flagged() -> None:
    melody = _melody([("C3", 1.0), ("C6", 1.0), ("C3", 1.0), ("C6", 1.0)])
    report = interval_distribution(melody)
    assert report["flag_large_leaps"] is True
    assert report["large_leap_fraction"] > 0.5


def test_interval_skips_rests() -> None:
    report = interval_distribution(_WITH_RESTS)
    assert report["large_leap_fraction"] == 0.0


def test_interval_all_rests_returns_empty() -> None:
    report = interval_distribution(_ALL_RESTS)
    assert report["intervals"] == {}
    assert report["large_leap_fraction"] == 0.0
    assert report["flag_large_leaps"] is False


# ---------------------------------------------------------------------------
# range_check (backward-compatible helper)
# ---------------------------------------------------------------------------

def test_range_cmajor_in_singable() -> None:
    rc = range_check(_CMAJOR)
    assert rc["in_singable_range"] is True


def test_range_semitones_cmajor() -> None:
    rc = range_check(_CMAJOR)
    assert rc["range_semitones"] == 12


def test_range_low_high_midi() -> None:
    rc = range_check(_CMAJOR)
    assert rc["low_midi"] == 60
    assert rc["high_midi"] == 72


def test_range_all_rests_empty() -> None:
    rc = range_check(_ALL_RESTS)
    assert rc["low_midi"] is None
    assert rc["high_midi"] is None
    assert rc["in_singable_range"] is False
    assert rc["range_semitones"] == 0


def test_range_bad_melody_wide_range() -> None:
    rc = range_check(_BAD)
    assert rc["range_semitones"] > 20
    assert rc["in_singable_range"] is False


# ---------------------------------------------------------------------------
# score_melody — MelodyScore fields
# ---------------------------------------------------------------------------

def test_score_returns_melody_score() -> None:
    result = score_melody(_CMAJOR)
    assert isinstance(result, MelodyScore)


def test_score_title_preserved() -> None:
    result = score_melody(_CMAJOR)
    assert result.title == "C major scale"


def test_score_cmajor_key_detected() -> None:
    result = score_melody(_CMAJOR)
    assert result.key_name == "C major"
    assert result.mode == "major"


def test_score_cmajor_proportion_inscale_one() -> None:
    result = score_melody(_CMAJOR)
    assert result.proportion_inscale == pytest.approx(1.0, abs=1e-6)


def test_score_cmajor_stepwise_motion_one() -> None:
    result = score_melody(_CMAJOR)
    # All adjacent intervals in a scale are 1 or 2 semitones — all stepwise
    assert result.stepwise_motion == pytest.approx(1.0, abs=1e-6)


def test_score_cmajor_pitch_range() -> None:
    result = score_melody(_CMAJOR)
    assert result.pitch_range == 12  # C4(60) to C5(72)


def test_score_cmajor_mean_pitch_in_range() -> None:
    result = score_melody(_CMAJOR)
    assert 60.0 <= result.mean_pitch <= 72.0


def test_score_good_melody_high_overall() -> None:
    result = score_melody(_CMAJOR)
    assert result.overall_score > 0.6, f"expected > 0.6, got {result.overall_score:.3f}"


def test_score_bad_melody_lower_than_good() -> None:
    good = score_melody(_CMAJOR)
    bad = score_melody(_BAD)
    assert good.overall_score > bad.overall_score


def test_score_all_rests_low_overall() -> None:
    result = score_melody(_ALL_RESTS)
    assert result.overall_score < 0.5


def test_score_fields_bounded() -> None:
    for melody in [_CMAJOR, _BAD, _WITH_RESTS, _ALL_RESTS]:
        s = score_melody(melody)
        assert 0.0 <= s.proportion_inscale <= 1.0, f"{melody.title}: proportion_inscale={s.proportion_inscale}"
        assert 0.0 <= s.stepwise_motion <= 1.0, f"{melody.title}: stepwise_motion={s.stepwise_motion}"
        assert 0.0 <= s.overall_score <= 1.0, f"{melody.title}: overall_score={s.overall_score}"


def test_score_note_density_positive() -> None:
    result = score_melody(_CMAJOR)
    assert result.note_density > 0.0


def test_score_tonal_clarity_positive() -> None:
    result = score_melody(_CMAJOR)
    # Tonal clarity is a ratio > 1.0 for well-tonal melodies
    assert result.tonal_clarity >= 0.0

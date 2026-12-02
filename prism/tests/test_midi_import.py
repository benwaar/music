"""Tests for the MIDI to Melody importer."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Generator

import pretty_midi
import pytest

from prism.data.midi_import import (
    _midi_to_pitch,
    _parse_xmidi_filename,
    _quantise,
    import_xmidi_batch,
    midi_to_melody,
)
from prism.schemas.melody import Analysis


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_analysis(**kwargs: str) -> Analysis:
    base: dict[str, str] = {"mood": "test"}
    base.update(kwargs)
    return Analysis(**base)


def _make_midi_file(
    notes: list[tuple[int, float, float]],
    tempo: float = 120.0,
) -> str:
    """Write a temporary MIDI file and return its path.

    notes: list of (pitch_midi, start_sec, end_sec)
    """
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    inst = pretty_midi.Instrument(program=0)
    for pitch, start, end in notes:
        inst.notes.append(pretty_midi.Note(velocity=80, pitch=pitch, start=start, end=end))
    pm.instruments.append(inst)
    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as fh:
        pm.write(fh.name)
        return fh.name


@pytest.fixture
def simple_midi() -> Generator[str, None, None]:
    """C4 for 1 beat, D4 for 1 beat at 120 BPM (1 beat = 0.5 sec)."""
    path = _make_midi_file([(60, 0.0, 0.5), (62, 0.5, 1.0)], tempo=120.0)
    yield path
    Path(path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# _midi_to_pitch
# ---------------------------------------------------------------------------


def test_midi_to_pitch_c3() -> None:
    assert _midi_to_pitch(48) == "C3"


def test_midi_to_pitch_c4() -> None:
    assert _midi_to_pitch(60) == "C4"


def test_midi_to_pitch_fsharp4() -> None:
    # F# = MIDI 66
    assert _midi_to_pitch(66) == "F#4"


def test_midi_to_pitch_asharp4() -> None:
    # A# = MIDI 70
    assert _midi_to_pitch(70) == "A#4"


def test_midi_to_pitch_b6() -> None:
    assert _midi_to_pitch(95) == "B6"


def test_midi_to_pitch_clamps_below() -> None:
    # MIDI 36 (C2) is below range → clamp to C3
    assert _midi_to_pitch(36) == "C3"


def test_midi_to_pitch_clamps_above() -> None:
    # MIDI 108 (C8) is above range → clamp to B6
    assert _midi_to_pitch(108) == "B6"


# ---------------------------------------------------------------------------
# _quantise
# ---------------------------------------------------------------------------


def test_quantise_exact_quarter() -> None:
    assert _quantise(0.25) == 0.25


def test_quantise_exact_one() -> None:
    assert _quantise(1.0) == 1.0


def test_quantise_rounds_to_half() -> None:
    assert _quantise(0.6) == 0.5


def test_quantise_rounds_to_one() -> None:
    assert _quantise(0.9) == 1.0


def test_quantise_rounds_to_two() -> None:
    assert _quantise(1.6) == 2.0


# ---------------------------------------------------------------------------
# midi_to_melody — round-trip
# ---------------------------------------------------------------------------


def test_round_trip_pitches(simple_midi: str) -> None:
    melody = midi_to_melody(simple_midi, title="test", analysis=_make_analysis())
    pitches = [n.note for n in melody.notes if n.note != "Rest"]
    assert "C4" in pitches
    assert "D4" in pitches


def test_round_trip_tempo(simple_midi: str) -> None:
    melody = midi_to_melody(simple_midi, title="test", analysis=_make_analysis())
    assert melody.tempo == 120


def test_round_trip_sharp_pitch() -> None:
    # F#4 (66) followed by G4 (67)
    path = _make_midi_file([(66, 0.0, 0.5), (67, 0.5, 1.0)], tempo=120.0)
    try:
        melody = midi_to_melody(path, title="sharp test", analysis=_make_analysis())
        pitches = [n.note for n in melody.notes if n.note != "Rest"]
        assert "F#4" in pitches
    finally:
        Path(path).unlink(missing_ok=True)


def test_round_trip_title_and_analysis(simple_midi: str) -> None:
    analysis = _make_analysis(style="classical")
    melody = midi_to_melody(simple_midi, title="My Tune", analysis=analysis)
    assert melody.title == "My Tune"
    assert melody.analysis.style == "classical"


# ---------------------------------------------------------------------------
# Rest detection
# ---------------------------------------------------------------------------


def test_rest_inserted_for_gap() -> None:
    # 120 BPM: 1 beat = 0.5 s
    # Note at 0.0–0.5 s, silence 0.5–1.0 s, note 1.0–1.5 s
    path = _make_midi_file([(60, 0.0, 0.5), (64, 1.0, 1.5)], tempo=120.0)
    try:
        melody = midi_to_melody(path, title="rest test", analysis=_make_analysis())
        assert any(n.note == "Rest" for n in melody.notes)
    finally:
        Path(path).unlink(missing_ok=True)


def test_no_spurious_rest_at_start() -> None:
    # Notes begin at t=0 — no rest should precede them
    path = _make_midi_file([(60, 0.0, 0.5), (62, 0.5, 1.0)], tempo=120.0)
    try:
        melody = midi_to_melody(path, title="no-rest test", analysis=_make_analysis())
        assert melody.notes[0].note != "Rest"
    finally:
        Path(path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Polyphony: take highest pitch
# ---------------------------------------------------------------------------


def test_polyphony_takes_highest_pitch() -> None:
    # G4 (67) and C4 (60) start at the same time → keep G4, drop C4
    path = _make_midi_file(
        [(67, 0.0, 0.5), (60, 0.0, 0.5), (62, 0.5, 1.0)],
        tempo=120.0,
    )
    try:
        melody = midi_to_melody(path, title="poly test", analysis=_make_analysis())
        pitches = [n.note for n in melody.notes if n.note != "Rest"]
        assert "G4" in pitches
        assert "C4" not in pitches
    finally:
        Path(path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# XMIDI filename parsing
# ---------------------------------------------------------------------------


def test_parse_xmidi_basic() -> None:
    result = _parse_xmidi_filename("XMIDI_Q1_Pop_12345678.midi")
    assert result == ("Q1", "Pop")


def test_parse_xmidi_happy_jazz() -> None:
    result = _parse_xmidi_filename("XMIDI_Happy_Jazz_00001234.midi")
    assert result == ("Happy", "Jazz")


def test_parse_xmidi_no_match() -> None:
    assert _parse_xmidi_filename("random_file.mid") is None


def test_parse_xmidi_case_insensitive_extension() -> None:
    result = _parse_xmidi_filename("XMIDI_Q2_Rock_99887766.MIDI")
    assert result is not None
    assert result == ("Q2", "Rock")


def test_parse_xmidi_non_xmidi_prefix_no_match() -> None:
    assert _parse_xmidi_filename("MIDI_Happy_Pop_00000001.midi") is None


# ---------------------------------------------------------------------------
# Label mapping → valid Analysis
# ---------------------------------------------------------------------------


def test_label_map_full_fields() -> None:
    mapping: dict[str, str | None] = {
        "mood": "happy",
        "style": "pop",
        "energy": "high",
        "movement": "bouncy",
        "character": "playful",
        "imagery": "sunshine",
        "rhythm": "steady",
    }
    analysis = Analysis(**mapping)
    assert analysis.mood == "happy"
    assert analysis.style == "pop"
    assert analysis.rhythm == "steady"


def test_label_map_partial_fields() -> None:
    # Only mood+style supplied — the rest are None — should still be valid
    analysis = Analysis(mood="sad", style="blues")
    assert analysis.mood == "sad"
    assert analysis.energy is None


# ---------------------------------------------------------------------------
# import_xmidi_batch
# ---------------------------------------------------------------------------


def test_batch_skips_bad_filenames(tmp_path: Path) -> None:
    valid = _make_midi_file([(60, 0.0, 0.5), (62, 0.5, 1.0)], tempo=120.0)
    shutil.copy(valid, tmp_path / "XMIDI_Happy_Pop_00000001.midi")
    shutil.copy(valid, tmp_path / "not_xmidi_format.midi")
    Path(valid).unlink(missing_ok=True)

    label_map: dict[str, dict[str, str | None]] = {
        "Happy": {"mood": "happy", "style": "pop"}
    }
    results = import_xmidi_batch(tmp_path, label_map)
    assert len(results) == 1
    assert results[0].analysis.mood == "happy"


def test_batch_limit(tmp_path: Path) -> None:
    valid = _make_midi_file([(60, 0.0, 0.5), (62, 0.5, 1.0)], tempo=120.0)
    for i in range(3):
        shutil.copy(valid, tmp_path / f"XMIDI_Happy_Pop_0000000{i}.midi")
    Path(valid).unlink(missing_ok=True)

    label_map: dict[str, dict[str, str | None]] = {
        "Happy": {"mood": "happy", "style": "pop"}
    }
    results = import_xmidi_batch(tmp_path, label_map, limit=2)
    assert len(results) == 2


def test_batch_compound_key_takes_priority(tmp_path: Path) -> None:
    valid = _make_midi_file([(60, 0.0, 0.5), (62, 0.5, 1.0)], tempo=120.0)
    shutil.copy(valid, tmp_path / "XMIDI_Happy_Pop_00000001.midi")
    Path(valid).unlink(missing_ok=True)

    label_map: dict[str, dict[str, str | None]] = {
        "Happy_Pop": {"mood": "joyful", "style": "pop"},
        "Happy": {"mood": "content", "style": "generic"},
    }
    results = import_xmidi_batch(tmp_path, label_map)
    assert len(results) == 1
    assert results[0].analysis.mood == "joyful"


def test_batch_genre_fallback_as_style(tmp_path: Path) -> None:
    # No label_map entry at all → genre name used as style
    valid = _make_midi_file([(60, 0.0, 0.5), (62, 0.5, 1.0)], tempo=120.0)
    shutil.copy(valid, tmp_path / "XMIDI_Happy_Jazz_00000001.midi")
    Path(valid).unlink(missing_ok=True)

    results = import_xmidi_batch(tmp_path, {})
    assert len(results) == 1
    assert results[0].analysis.style == "jazz"

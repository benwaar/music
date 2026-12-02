"""Tests for prism.data.playback."""

import wave
from pathlib import Path

import pretty_midi
import pytest

from prism.data.encoder import NOTE_TO_MIDI
from prism.data.playback import melody_to_midi, render_audio
from prism.schemas.melody import Analysis, Melody, Note

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_ANALYSIS = Analysis(mood="happy")


def _make_melody(notes: list[Note], tempo: int = 120) -> Melody:
    return Melody(title="Test", tempo=tempo, analysis=_ANALYSIS, notes=notes)


@pytest.fixture()
def simple_melody() -> Melody:
    return _make_melody(
        [
            Note(note="C4", beats=1.0),
            Note(note="E4", beats=1.0),
            Note(note="G4", beats=1.0),
        ]
    )


@pytest.fixture()
def melody_with_rest() -> Melody:
    return _make_melody(
        [
            Note(note="C4", beats=1.0),
            Note(note="Rest", beats=1.0),
            Note(note="G4", beats=1.0),
        ]
    )


# ---------------------------------------------------------------------------
# melody_to_midi
# ---------------------------------------------------------------------------


def test_returns_pretty_midi_instance(simple_melody: Melody) -> None:
    result = melody_to_midi(simple_melody)
    assert isinstance(result, pretty_midi.PrettyMIDI)


def test_note_count_excludes_rests(melody_with_rest: Melody) -> None:
    midi = melody_to_midi(melody_with_rest)
    total_notes = sum(len(inst.notes) for inst in midi.instruments)
    assert total_notes == 2  # Rest not counted


def test_note_count_all_notes(simple_melody: Melody) -> None:
    midi = melody_to_midi(simple_melody)
    total_notes = sum(len(inst.notes) for inst in midi.instruments)
    assert total_notes == 3


def test_pitch_mapping_c4(simple_melody: Melody) -> None:
    """C4 in our encoder should map to MIDI 60 (standard middle C)."""
    midi = melody_to_midi(simple_melody)
    pitches = sorted(n.pitch for inst in midi.instruments for n in inst.notes)
    assert NOTE_TO_MIDI["C4"] == 60
    assert 60 in pitches


def test_pitch_mapping_matches_encoder(simple_melody: Melody) -> None:
    midi = melody_to_midi(simple_melody)
    expected = {NOTE_TO_MIDI["C4"], NOTE_TO_MIDI["E4"], NOTE_TO_MIDI["G4"]}
    actual = {n.pitch for inst in midi.instruments for n in inst.notes}
    assert actual == expected


def test_rest_creates_gap(melody_with_rest: Melody) -> None:
    """Rest note should leave a gap between the two sounding notes."""
    midi = melody_to_midi(melody_with_rest)
    notes = sorted(
        (n for inst in midi.instruments for n in inst.notes),
        key=lambda n: n.start,
    )
    # second note starts where the rest ends (1 beat + 1 beat gap at 120bpm = 1s gap)
    assert len(notes) == 2
    # At 120bpm: 1 beat = 0.5s. First note ends at 0.5s, second starts at 1.0s.
    assert notes[0].end == pytest.approx(0.5, abs=1e-6)
    assert notes[1].start == pytest.approx(1.0, abs=1e-6)


def test_tempo_set_on_midi(simple_melody: Melody) -> None:
    """Initial tempo should match melody.tempo."""
    midi = melody_to_midi(simple_melody)
    # PrettyMIDI stores tempo changes; first change should equal our tempo
    times, tempos = midi.get_tempo_changes()
    assert len(tempos) >= 1
    assert tempos[0] == pytest.approx(120.0, abs=0.1)


def test_velocity_is_100(simple_melody: Melody) -> None:
    midi = melody_to_midi(simple_melody)
    for inst in midi.instruments:
        for note in inst.notes:
            assert note.velocity == 100


# ---------------------------------------------------------------------------
# render_audio
# ---------------------------------------------------------------------------


def test_render_audio_creates_wav(tmp_path: Path, simple_melody: Melody) -> None:
    out = tmp_path / "test.wav"
    result = render_audio(simple_melody, out)
    assert result == out
    assert out.exists()
    assert out.stat().st_size > 0


def test_render_audio_valid_wav(tmp_path: Path, simple_melody: Melody) -> None:
    out = tmp_path / "test.wav"
    render_audio(simple_melody, out)
    with wave.open(str(out), "r") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 44100


def test_render_audio_creates_parent_dirs(tmp_path: Path, simple_melody: Melody) -> None:
    out = tmp_path / "nested" / "dir" / "output.wav"
    render_audio(simple_melody, out)
    assert out.exists()

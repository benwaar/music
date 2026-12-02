import json
import shutil
from pathlib import Path

import pytest
import torch

from prism.data import (
    encode_analysis,
    encode_notes,
    load_melodies,
    load_melody,
    pad_or_truncate,
)
from prism.data.encoder import NOTE_TO_MIDI
from prism.schemas.melody import Analysis, Melody, Note

FIXTURE = Path(__file__).parent / "fixtures" / "bright-folk-dance-in-c.json"


def test_load_fixture() -> None:
    melody = load_melody(FIXTURE)
    assert isinstance(melody, Melody)
    assert len(melody.notes) == 32


def test_load_dir_skips_bad(tmp_path: Path) -> None:
    shutil.copy(FIXTURE, tmp_path / "fixture.json")
    (tmp_path / "broken.json").write_text('{"not": "a melody"}')
    melodies = load_melodies(tmp_path)
    assert len(melodies) == 1
    assert melodies[0].title == "Bright Folk Dance in C"


def _single_note(pitch: str) -> Melody:
    return Melody(
        title="t",
        tempo=80,
        analysis=Analysis(mood="calm"),
        notes=[Note(note=pitch, beats=1.0), Note(note="Rest", beats=1.0)],
    )


def test_encode_c4() -> None:
    assert NOTE_TO_MIDI["C4"] == 60


def test_encode_rest() -> None:
    assert NOTE_TO_MIDI["Rest"] == -1


def test_encode_fsharp4() -> None:
    assert NOTE_TO_MIDI["F#4"] == 66


def test_encode_bflat5() -> None:
    assert NOTE_TO_MIDI["Bb5"] == 82


def test_encode_notes_shape() -> None:
    melody = _single_note("C4")
    t = encode_notes(melody)
    assert t.shape == (2, 2)
    assert t[0, 0].item() == 60.0
    assert t[1, 0].item() == -1.0


def test_pad_short() -> None:
    t = torch.ones(3, 2)
    out = pad_or_truncate(t, 10)
    assert out.shape == (10, 2)
    assert torch.all(out[3:] == 0)
    assert torch.all(out[:3] == 1)


def test_truncate_long() -> None:
    t = torch.ones(20, 2)
    out = pad_or_truncate(t, 10)
    assert out.shape == (10, 2)


def test_multihot_comma_separated() -> None:
    analysis = Analysis(mood="melancholy, wistful")
    vec = encode_analysis(analysis)

    from prism.data.labels import LABEL_VOCAB

    mood_offset = 0
    mood_vocab = LABEL_VOCAB["mood"]
    melancholy_idx = mood_offset + mood_vocab.index("melancholy")
    wistful_idx = mood_offset + mood_vocab.index("wistful")

    assert vec[melancholy_idx].item() == 1.0
    assert vec[wistful_idx].item() == 1.0

    total = sum(len(v) for v in LABEL_VOCAB.values())
    assert vec.shape[0] == total
    assert vec.sum().item() == 2.0

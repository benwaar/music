"""Melody data augmentation: transposition, tempo scaling, corpus expansion."""
import random

from prism.data.encoder import NOTE_TO_MIDI, _CHROMATIC
from prism.schemas.config import AugmentConfig
from prism.schemas.melody import Melody, Note

# Reverse map: MIDI integer → canonical note name (sharps only)
_MIDI_TO_NOTE: dict[int, str] = {}
for _octave in range(3, 7):
    _base = 48 + (_octave - 3) * 12  # C3 = 48
    for _i, _name in enumerate(_CHROMATIC):
        _MIDI_TO_NOTE[_base + _i] = f"{_name}{_octave}"
del _octave, _base, _i, _name

MIDI_MIN = 48  # C3
MIDI_MAX = 95  # B6


def transpose(melody: Melody, semitones: int) -> Melody:
    """Shift all non-Rest notes by semitones; clamp to C3–B6."""
    new_notes: list[Note] = []
    for n in melody.notes:
        if n.note == "Rest":
            new_notes.append(n)
        else:
            shifted = max(MIDI_MIN, min(MIDI_MAX, NOTE_TO_MIDI[n.note] + semitones))
            new_notes.append(Note(note=_MIDI_TO_NOTE[shifted], beats=n.beats))
    label = f"{semitones:+d}st"
    return melody.model_copy(update={"notes": new_notes, "title": f"{melody.title} ({label})"})


def tempo_scale(melody: Melody, factor: float) -> Melody:
    """Scale beat durations by factor; adjust tempo inversely, clamped to 40–300."""
    new_notes = [Note(note=n.note, beats=n.beats * factor) for n in melody.notes]
    clamped_tempo = max(40, min(300, round(melody.tempo / factor)))
    return melody.model_copy(update={"notes": new_notes, "tempo": clamped_tempo})


def augment_dataset(melodies: list[Melody], config: AugmentConfig) -> list[Melody]:
    """Return original melodies plus randomly augmented copies."""
    rng = random.Random(config.seed)
    result: list[Melody] = list(melodies)
    for melody in melodies:
        for _ in range(config.augmentations_per_melody):
            semitones = rng.randint(-config.max_transpose, config.max_transpose)
            factor = rng.uniform(1.0 / config.max_tempo_factor, config.max_tempo_factor)
            augmented = tempo_scale(transpose(melody, semitones), factor)
            result.append(augmented)
    return result

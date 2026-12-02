"""MIDI to Melody importer for the Prism project."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import pretty_midi

from prism.schemas.melody import Analysis, Melody, Note

logger = logging.getLogger(__name__)

_CHROMATIC = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_MIDI_MIN = 48  # C3
_MIDI_MAX = 95  # B6
_QUANTISE_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]
_XMIDI_RE = re.compile(r"XMIDI_([^_]+)_([^_]+)_\d+\.midi?$", re.IGNORECASE)
_EMPTY_MAP: dict[str, str | None] = {}


def _midi_to_pitch(midi_num: int) -> str:
    """Convert a MIDI note number to a pitch name string.

    Output uses sharps only (C#, D#, F#, G#, A#). Clamps to C3–B6.
    """
    clamped = max(_MIDI_MIN, min(_MIDI_MAX, midi_num))
    offset = clamped - _MIDI_MIN
    pitch_class = offset % 12
    octave = 3 + offset // 12
    return f"{_CHROMATIC[pitch_class]}{octave}"


def _quantise(beats: float) -> float:
    """Snap a beat duration to the nearest standard subdivision.

    Grid: 0.25, 0.5, 1.0, 2.0, 4.0 beats.
    """
    return min(_QUANTISE_GRID, key=lambda g: abs(g - beats))


def _extract_melody_notes(instrument: Any, tempo_bpm: float) -> list[Note]:
    """Extract a monophonic melody from a pretty_midi Instrument.

    Polyphony is resolved by keeping the highest-pitch note at each
    simultaneous timestep. Gaps between notes become Rest entries.
    Durations are quantised to [0.25, 0.5, 1.0, 2.0, 4.0] beats.
    """
    raw_notes: list[Any] = list(instrument.notes)
    if not raw_notes:
        return []

    sorted_notes = sorted(raw_notes, key=lambda n: float(n.start))

    # Resolve polyphony: same start time → keep highest pitch
    deduped: list[Any] = []
    for note in sorted_notes:
        if deduped and abs(float(note.start) - float(deduped[-1].start)) < 0.02:
            if int(note.pitch) > int(deduped[-1].pitch):
                deduped[-1] = note
        else:
            deduped.append(note)

    seconds_per_beat = 60.0 / tempo_bpm
    result: list[Note] = []
    prev_end: float = float(deduped[0].start)

    for note in deduped:
        start = float(note.start)
        end = float(note.end)
        gap_secs = start - prev_end

        if gap_secs > 0.01:
            rest_beats = max(0.25, _quantise(gap_secs / seconds_per_beat))
            result.append(Note(note="Rest", beats=rest_beats))

        note_beats = max(0.25, _quantise((end - start) / seconds_per_beat))
        result.append(Note(note=_midi_to_pitch(int(note.pitch)), beats=note_beats))
        prev_end = end

    return result


def midi_to_melody(
    midi_path: str | Path,
    title: str,
    analysis: Analysis,
) -> Melody:
    """Parse a MIDI file and return a Melody.

    Track selection:
    - Single instrument → use it directly.
    - Multiple instruments → pick the one with the highest mean pitch
      (heuristic for the melody line).

    Durations are quantised; gaps become Rest notes.
    """
    pm: Any = pretty_midi.PrettyMIDI(str(midi_path))

    tempo_times: Any
    tempos: Any
    _, tempos = pm.get_tempo_changes()
    tempo_bpm: float = float(tempos[0]) if len(tempos) > 0 else 120.0
    tempo_int = max(40, min(300, round(tempo_bpm)))

    instruments: list[Any] = [i for i in pm.instruments if not i.is_drum and i.notes]
    if not instruments:
        raise ValueError(f"No melodic instrument tracks found in {midi_path}")

    if len(instruments) == 1:
        track = instruments[0]
    else:
        track = max(
            instruments,
            key=lambda i: sum(int(n.pitch) for n in i.notes) / len(i.notes),
        )

    notes = _extract_melody_notes(track, tempo_bpm)
    if len(notes) < 2:
        raise ValueError(f"Too few notes extracted from {midi_path} (got {len(notes)})")

    return Melody(title=title, tempo=tempo_int, analysis=analysis, notes=notes)


def _parse_xmidi_filename(filename: str) -> tuple[str, str] | None:
    """Extract (emotion, genre) from an XMIDI filename.

    Expected pattern: XMIDI_<Emotion>_<Genre>_<ID>.midi
    Returns None if the filename does not match.
    """
    match = _XMIDI_RE.search(filename)
    if not match:
        return None
    return match.group(1), match.group(2)


def import_xmidi_batch(
    midi_dir: str | Path,
    label_map: dict[str, dict[str, str | None]],
    limit: int | None = None,
) -> list[Melody]:
    """Import a directory of XMIDI files into Melody objects.

    Filename format: XMIDI_<Emotion>_<Genre>_<ID>.midi

    label_map keys can be either ``"Emotion_Genre"`` or just ``"Emotion"``.
    The more specific key takes priority. Values are dicts with any subset
    of the 7 Analysis fields; missing fields default to None.

    Files that fail to parse are skipped with a warning.
    """
    midi_dir = Path(midi_dir)
    files = sorted(midi_dir.glob("*.midi")) + sorted(midi_dir.glob("*.mid"))
    if limit is not None:
        files = files[:limit]

    results: list[Melody] = []
    for path in files:
        parsed = _parse_xmidi_filename(path.name)
        if parsed is None:
            logger.warning("Skipping %s — does not match XMIDI pattern", path.name)
            continue

        emotion, genre = parsed
        compound_key = f"{emotion}_{genre}"
        mapping: dict[str, str | None] = (
            label_map.get(compound_key)
            or label_map.get(emotion)
            or _EMPTY_MAP
        )

        try:
            analysis = Analysis(
                mood=mapping.get("mood"),
                style=mapping.get("style") or genre.lower(),
                energy=mapping.get("energy"),
                movement=mapping.get("movement"),
                character=mapping.get("character"),
                imagery=mapping.get("imagery"),
                rhythm=mapping.get("rhythm"),
            )
            title = f"{emotion} {genre} — {path.stem}"
            melody = midi_to_melody(path, title=title, analysis=analysis)
            results.append(melody)
        except Exception as exc:
            logger.warning("Skipping %s: %s", path.name, exc)

    return results

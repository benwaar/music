"""MIDI playback: convert Melody schema to PrettyMIDI and render to WAV."""

import wave
from pathlib import Path

import numpy as np
import pretty_midi

from prism.data.encoder import NOTE_TO_MIDI
from prism.schemas.melody import Melody

_SAMPLE_RATE = 44100
_DEFAULT_VELOCITY = 100
_DEFAULT_PROGRAM = 0  # Acoustic Grand Piano


def melody_to_midi(melody: Melody) -> pretty_midi.PrettyMIDI:
    """Convert a Melody to a PrettyMIDI object.

    Rests advance the cursor without sounding a note. Non-rest notes use
    velocity 100. Tempo comes from melody.tempo.
    """
    midi = pretty_midi.PrettyMIDI(initial_tempo=float(melody.tempo))
    instrument = pretty_midi.Instrument(program=_DEFAULT_PROGRAM)

    seconds_per_beat = 60.0 / melody.tempo
    cursor = 0.0

    for note in melody.notes:
        duration = note.beats * seconds_per_beat
        if note.note != "Rest":
            midi_pitch = NOTE_TO_MIDI[note.note]
            instrument.notes.append(
                pretty_midi.Note(
                    velocity=_DEFAULT_VELOCITY,
                    pitch=midi_pitch,
                    start=cursor,
                    end=cursor + duration,
                )
            )
        cursor += duration

    midi.instruments.append(instrument)
    return midi


def render_audio(melody: Melody, out_path: Path) -> Path:
    """Render a Melody to a WAV file using pretty_midi's built-in synthesiser.

    Uses PrettyMIDI.synthesize() — no FluidSynth system dependency required.
    Returns out_path.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    midi = melody_to_midi(melody)
    audio: np.ndarray = midi.synthesize(fs=_SAMPLE_RATE)

    # Clip to [-1, 1] then convert to int16 PCM for WAV
    audio = np.clip(audio, -1.0, 1.0)
    audio_int16 = (audio * 32767).astype(np.int16)

    with wave.open(str(out_path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(_SAMPLE_RATE)
        wf.writeframes(audio_int16.tobytes())

    return out_path

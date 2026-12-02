"""Auto-labelling of Melody objects from melody-features analysis.

Derives perceptual labels (mood, energy, movement, character, imagery, rhythm)
from computational features extracted by the melody-features library
(Whyatt & Harrison 2026). A PoC approach until human-annotated labels are
available.
"""

from pathlib import Path

from prism.data.loader import load_melodies
from prism.data.music_theory import score_melody
from prism.schemas.melody import Analysis, Melody


# ---------------------------------------------------------------------------
# Heuristic thresholds
# ---------------------------------------------------------------------------

_HIGH_CLARITY = 0.7
_LOW_CLARITY = 0.4
_HIGH_INSCALE = 0.7
_LOW_INSCALE = 0.4

_HIGH_DENSITY = 4.0   # notes/sec
_LOW_DENSITY = 2.0
_HIGH_NPVI = 0.5
_LOW_NPVI = 0.3

_FLOWING_STEP = 0.7
_ANGULAR_STEP = 0.3

_WIDE_RANGE = 24      # semitones
_NARROW_RANGE = 12
_HIGH_MEAN_PITCH = 72
_LOW_MEAN_PITCH = 55

_STEADY_NPVI = 0.2
_SYNCOPATED_NPVI = 0.6


# ---------------------------------------------------------------------------
# Individual label mappers
# ---------------------------------------------------------------------------

def _mood(detected_mode: str, tonal_clarity: float) -> str:
    high = tonal_clarity >= _HIGH_CLARITY
    if "minor" in detected_mode:
        return "melancholic" if high else "tense"
    # major or unknown — treat unknown as major
    return "bright" if high else "wistful"


def _energy(note_density: float, npvi: float) -> str:
    if note_density > _HIGH_DENSITY and npvi > _HIGH_NPVI:
        return "high"
    if note_density < _LOW_DENSITY and npvi < _LOW_NPVI:
        return "low"
    return "medium"


def _movement(stepwise_motion: float) -> str:
    if stepwise_motion > _FLOWING_STEP:
        return "flowing"
    if stepwise_motion < _ANGULAR_STEP:
        return "angular"
    return "moderate"


def _character(tonal_clarity: float, proportion_inscale: float) -> str:
    if tonal_clarity > _HIGH_CLARITY and proportion_inscale > _HIGH_INSCALE:
        return "structured"
    if tonal_clarity < _LOW_CLARITY and proportion_inscale < _LOW_INSCALE:
        return "experimental"
    return "mixed"


def _imagery(pitch_range: int, mean_pitch: float) -> str:
    if pitch_range > _WIDE_RANGE:
        return "expansive"
    if pitch_range < _NARROW_RANGE and mean_pitch > _HIGH_MEAN_PITCH:
        return "ethereal"
    if pitch_range < _NARROW_RANGE and mean_pitch < _LOW_MEAN_PITCH:
        return "grounded"
    return "open"


def _rhythm(npvi: float) -> str:
    if npvi < _STEADY_NPVI:
        return "steady"
    if npvi > _SYNCOPATED_NPVI:
        return "syncopated"
    return "moderate"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def auto_label(melody: Melody) -> Melody:
    """Return a copy of *melody* with Analysis fields derived from features.

    Uses ``score_melody()`` to extract all melody-features values, then maps
    them to perceptual labels via fixed heuristics. The ``style`` field is
    left as ``None`` — it would require genre inference outside the feature
    set.
    """
    score = score_melody(melody)

    new_analysis = Analysis(
        mood=_mood(score.mode, score.tonal_clarity),
        style=None,
        energy=_energy(score.note_density, score.npvi),
        movement=_movement(score.stepwise_motion),
        character=_character(score.tonal_clarity, score.proportion_inscale),
        imagery=_imagery(score.pitch_range, score.mean_pitch),
        rhythm=_rhythm(score.npvi),
    )

    return melody.model_copy(update={"analysis": new_analysis})


def label_corpus(data_dir: Path) -> list[Melody]:
    """Load all melodies from *data_dir* and auto-label each one."""
    melodies = load_melodies(data_dir)
    return [auto_label(m) for m in melodies]

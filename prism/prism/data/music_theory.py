"""Music theory analysis and quality scoring for Melody objects.

Grounds analysis in peer-reviewed computational musicology features rather
than hand-rolled heuristics.

Based on: Whyatt & Harrison (2026), "Computational Features for Symbolic
Melody Analysis", arXiv:2608.19061. Implements features from the
melody-features Python package (v1.3.4).
"""

from typing import TypedDict

from melody_features import (
    key,
    mode,
    note_density,
    npvi,
    proportion_inscale,
    stepwise_motion,
    tonal_clarity,
    mean_pitch as mf_mean_pitch,
    pitch_range as mf_pitch_range,
)
from melody_features.core.representations import Melody as MFMelody
from pydantic import BaseModel, field_validator

from prism.data.encoder import NOTE_TO_MIDI
from prism.schemas.melody import Melody


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

_BEATS_PER_SECOND_AT_120: float = 2.0  # 120 bpm = 2 beats/sec


def prism_to_mf(melody: Melody) -> MFMelody:
    """Convert a Prism Melody to a melody-features MFMelody.

    Rest notes are skipped — they create timing gaps rather than pitched events.
    Beat durations are converted to seconds assuming the melody's tempo.
    """
    beats_per_second = melody.tempo / 60.0
    seconds_per_beat = 1.0 / beats_per_second

    pitches: list[int] = []
    starts: list[float] = []
    ends: list[float] = []

    cursor: float = 0.0
    for note in melody.notes:
        duration_secs = note.beats * seconds_per_beat
        if note.note != "Rest":
            midi = NOTE_TO_MIDI[note.note]
            pitches.append(midi)
            starts.append(cursor)
            ends.append(cursor + duration_secs * 0.95)  # slight gap to avoid overlap
        cursor += duration_secs

    if not pitches:
        # Return a minimal valid melody (single C4) so callers don't crash.
        # Features will be uninformative but won't raise.
        pitches = [60]
        starts = [0.0]
        ends = [0.9]

    return MFMelody.from_notes(
        pitches=pitches,
        starts=starts,
        ends=ends,
        tempo=float(melody.tempo),
        melody_id=melody.title,
    )


# ---------------------------------------------------------------------------
# TypedDicts — kept for backward-compatible helper functions
# ---------------------------------------------------------------------------

class IntervalReport(TypedDict):
    intervals: dict[int, int]
    large_leap_fraction: float
    flag_large_leaps: bool


class RangeReport(TypedDict):
    range_semitones: int
    mean_pitch: float
    in_singable_range: bool
    low_midi: int | None
    high_midi: int | None


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

class MelodyScore(BaseModel):
    """Quality report for a single melody, grounded in melody-features library."""

    title: str
    key_name: str              # detected key e.g. "C major"
    mode: str                  # "major" or "minor"
    tonal_clarity: float       # ratio of top two key correlation values (higher = clearer)
    proportion_inscale: float  # fraction of notes in the detected key (0–1)
    stepwise_motion: float     # fraction of intervals that are steps (0–1)
    pitch_range: int           # range in semitones
    mean_pitch: float          # mean MIDI pitch number
    note_density: float        # notes per second
    npvi: float                # normalised pairwise variability index (rhythm regularity)
    overall_score: float       # weighted combination for quick ranking (0–1)

    @field_validator("proportion_inscale", "stepwise_motion", "overall_score")
    @classmethod
    def _clamp_01(cls, v: float) -> float:
        return max(0.0, min(1.0, v))


# ---------------------------------------------------------------------------
# Backward-compatible helpers (used in tests and corpus_quality.py)
# ---------------------------------------------------------------------------

def interval_distribution(melody: Melody) -> IntervalReport:
    """Histogram of semitone jumps between consecutive non-Rest notes.

    Flags the report when more than 50% of intervals exceed one octave.
    """
    pitches = [NOTE_TO_MIDI[n.note] for n in melody.notes if n.note != "Rest"]

    if len(pitches) < 2:
        return IntervalReport(intervals={}, large_leap_fraction=0.0, flag_large_leaps=False)

    intervals = [abs(pitches[i + 1] - pitches[i]) for i in range(len(pitches) - 1)]
    histogram: dict[int, int] = {}
    for iv in intervals:
        histogram[iv] = histogram.get(iv, 0) + 1

    large = sum(1 for iv in intervals if iv > 12)
    fraction = large / len(intervals)
    return IntervalReport(intervals=histogram, large_leap_fraction=fraction, flag_large_leaps=fraction > 0.5)


def range_check(melody: Melody) -> RangeReport:
    """Return total pitch range, mean pitch, and singable-range flag (C3–C5)."""
    _SINGABLE_LOW = 48   # C3
    _SINGABLE_HIGH = 72  # C5

    pitches = [NOTE_TO_MIDI[n.note] for n in melody.notes if n.note != "Rest"]
    if not pitches:
        return RangeReport(range_semitones=0, mean_pitch=0.0, in_singable_range=False,
                           low_midi=None, high_midi=None)

    low = min(pitches)
    high = max(pitches)
    return RangeReport(
        range_semitones=high - low,
        mean_pitch=sum(pitches) / len(pitches),
        in_singable_range=(low >= _SINGABLE_LOW and high <= _SINGABLE_HIGH),
        low_midi=low,
        high_midi=high,
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def score_melody(melody: Melody) -> MelodyScore:
    """Convert to melody-features Melody, extract features, return MelodyScore.

    Overall score weights:
      - proportion_inscale  0.35  (tonal quality — replaces key_coherence)
      - stepwise_motion     0.25  (melodic smoothness)
      - npvi_score          0.20  (rhythm regularity — low nPVI = regular)
      - range_fitness       0.20  (penalise extremes outside C3–C5)

    Each feature extraction is wrapped in try/except; failures fall back to
    neutral defaults so a single bad melody never crashes a corpus run.
    """
    pitches = [NOTE_TO_MIDI[n.note] for n in melody.notes if n.note != "Rest"]

    # Short-circuit: melody with no pitched notes gets all-zero scores.
    if not pitches:
        return MelodyScore(
            title=melody.title,
            key_name="unknown",
            mode="unknown",
            tonal_clarity=0.0,
            proportion_inscale=0.0,
            stepwise_motion=0.0,
            pitch_range=0,
            mean_pitch=0.0,
            note_density=0.0,
            npvi=0.0,
            overall_score=0.0,
        )

    mf = prism_to_mf(melody)

    # --- key / mode ---
    key_name = "unknown"
    detected_mode = "unknown"
    try:
        key_name = str(key(mf))
        detected_mode = str(mode(mf))
    except Exception:
        pass

    # --- tonal_clarity — takes pitches list ---
    tonal_clarity_val: float = 0.0
    try:
        tonal_clarity_val = float(tonal_clarity(pitches)) if pitches else 0.0
    except Exception:
        pass

    # --- proportion_inscale — takes MFMelody ---
    inscale_val: float = 0.0
    try:
        inscale_val = float(proportion_inscale(mf))
    except Exception:
        pass

    # --- stepwise_motion — takes pitches list ---
    stepwise_val: float = 0.0
    try:
        stepwise_val = float(stepwise_motion(pitches)) if len(pitches) >= 2 else 0.0
    except Exception:
        pass

    # --- pitch_range — compute manually to avoid numpy bug ---
    pitch_range_val: int = 0
    try:
        pitch_range_val = (max(pitches) - min(pitches)) if pitches else 0
    except Exception:
        pass

    # --- mean_pitch ---
    mean_pitch_val: float = 0.0
    try:
        mean_pitch_val = float(mf_mean_pitch(pitches)) if pitches else 0.0
    except Exception:
        pass

    # --- note_density — takes MFMelody ---
    note_density_val: float = 0.0
    try:
        note_density_val = float(note_density(mf))
    except Exception:
        pass

    # --- nPVI — takes starts/ends lists ---
    npvi_val: float = 0.0
    try:
        starts = mf.onsets.tolist() if hasattr(mf, "onsets") else []
        dur_ends = mf.offsets.tolist() if hasattr(mf, "offsets") else []
        if len(starts) >= 2 and len(dur_ends) >= 2:
            npvi_val = float(npvi(starts, dur_ends))
    except Exception:
        pass

    # --- overall score ---
    # nPVI: low = regular (good for melody), remap to 0-1 score where 0 nPVI = 1.0
    # Cap npvi at 100 for scoring purposes
    npvi_score = max(0.0, 1.0 - min(npvi_val, 100.0) / 100.0)

    # Range fitness: penalise each octave outside C3(48)–C5(72)
    _SINGABLE_LOW = 48
    _SINGABLE_HIGH = 72
    if pitches:
        low_penalty = max(0, _SINGABLE_LOW - min(pitches)) / 12.0
        high_penalty = max(0, max(pitches) - _SINGABLE_HIGH) / 12.0
        range_fitness = max(0.0, 1.0 - low_penalty - high_penalty)
    else:
        range_fitness = 0.0

    overall = (
        0.35 * inscale_val
        + 0.25 * stepwise_val
        + 0.20 * npvi_score
        + 0.20 * range_fitness
    )

    return MelodyScore(
        title=melody.title,
        key_name=key_name,
        mode=detected_mode,
        tonal_clarity=tonal_clarity_val,
        proportion_inscale=inscale_val,
        stepwise_motion=stepwise_val,
        pitch_range=pitch_range_val,
        mean_pitch=mean_pitch_val,
        note_density=note_density_val,
        npvi=npvi_val,
        overall_score=overall,
    )

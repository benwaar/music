import re
from typing import Optional
from pydantic import BaseModel, field_validator, model_validator

_PITCH_RE = re.compile(r"^[A-G][#b]?[3-6]$")


class Note(BaseModel):
    note: str
    beats: float

    @field_validator("note")
    @classmethod
    def validate_note(cls, v: str) -> str:
        if v != "Rest" and not _PITCH_RE.match(v):
            raise ValueError(f"invalid note: {v!r} — must be 'Rest' or pitch like C4, F#4, Bb5")
        return v

    @field_validator("beats")
    @classmethod
    def validate_beats(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("beats must be > 0")
        return v


class Analysis(BaseModel):
    mood: Optional[str] = None
    style: Optional[str] = None
    energy: Optional[str] = None
    movement: Optional[str] = None
    character: Optional[str] = None
    imagery: Optional[str] = None
    rhythm: Optional[str] = None

    @model_validator(mode="after")
    def at_least_one_field(self) -> "Analysis":
        values = [self.mood, self.style, self.energy, self.movement, self.character, self.imagery, self.rhythm]
        if all(v is None for v in values):
            raise ValueError("at least one analysis field must be non-None")
        return self


class Melody(BaseModel):
    title: str
    tempo: int
    analysis: Analysis
    notes: list[Note]

    @field_validator("tempo")
    @classmethod
    def validate_tempo(cls, v: int) -> int:
        if not (40 <= v <= 300):
            raise ValueError("tempo must be between 40 and 300 inclusive")
        return v

    @field_validator("notes")
    @classmethod
    def validate_notes(cls, v: list[Note]) -> list[Note]:
        if len(v) < 2:
            raise ValueError("notes must contain at least 2 entries")
        return v

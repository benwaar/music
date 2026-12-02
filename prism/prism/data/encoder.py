import torch

from prism.schemas.melody import Melody

_CHROMATIC = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_FLAT_TO_SHARP = {
    "Cb": "B", "Db": "C#", "Eb": "D#", "Fb": "E",
    "Gb": "F#", "Ab": "G#", "Bb": "A#",
}

NOTE_TO_MIDI: dict[str, int] = {"Rest": -1}
for _octave in range(3, 7):
    _base = 48 + (_octave - 3) * 12  # C3 = 48
    for _i, _name in enumerate(_CHROMATIC):
        NOTE_TO_MIDI[f"{_name}{_octave}"] = _base + _i
    for _flat, _sharp in _FLAT_TO_SHARP.items():
        NOTE_TO_MIDI[f"{_flat}{_octave}"] = NOTE_TO_MIDI[f"{_sharp}{_octave}"]
del _octave, _base, _i, _name, _flat, _sharp


def encode_notes(melody: Melody) -> torch.Tensor:
    """Convert melody notes to (N, 2) float tensor: col 0 = MIDI int, col 1 = beats."""
    rows = [[float(NOTE_TO_MIDI[n.note]), n.beats] for n in melody.notes]
    return torch.tensor(rows, dtype=torch.float32)


def pad_or_truncate(tensor: torch.Tensor, max_len: int) -> torch.Tensor:
    """Pad with zeros or truncate to (max_len, 2)."""
    n = tensor.shape[0]
    if n >= max_len:
        return tensor[:max_len]
    padding = torch.zeros(max_len - n, 2, dtype=tensor.dtype)
    return torch.cat([tensor, padding], dim=0)

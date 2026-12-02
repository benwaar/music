"""Cross-modal head: maps VAE latent vectors to visual parameters."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from prism.schemas.melody import Melody
from prism.schemas.visual import CrossModalConfig, VisualParams

# --- Keyword sets for proxy target derivation ---

_WARM_MOOD = {
    "bright", "playful", "cheerful", "joyful", "happy", "triumphant",
    "energetic", "festive", "vibrant", "dance", "sunny", "light", "buoyant",
}
_COOL_MOOD = {
    "melancholic", "dark", "mysterious", "sad", "somber", "brooding",
    "haunting", "eerie", "mournful", "minor", "moody", "wistful", "pensive",
}

_HIGH_ENERGY = {
    "high", "energetic", "intense", "vigorous", "powerful", "strong",
    "dynamic", "forceful", "driving",
}
_LOW_ENERGY = {
    "low", "calm", "restrained", "gentle", "quiet", "soft", "moderate",
    "delicate", "minimal", "subdued",
}

_HIGH_MOTION = {
    "flowing", "soaring", "sweeping", "ascending", "dancing", "gliding",
    "rising", "rushing", "tumbling", "spiralling",
}
_LOW_MOTION = {
    "angular", "steady", "static", "measured", "minimal", "grounded",
    "arching", "deliberate", "contained",
}

_SMOOTH_TEXTURE = {
    "legato", "smooth", "flowing", "gentle", "lyrical", "sustained", "silky",
}
_ROUGH_TEXTURE = {
    "staccato", "bouncy", "percussive", "sharp", "crisp", "rhythmic",
    "accented", "clipped", "detached", "punchy",
}


# --- CrossModalHead network ---


class CrossModalHead(nn.Module):
    """MLP mapping latent_dim → visual_dim visual parameters.

    Architecture: latent_dim → hidden_dims[0] → ... → hidden_dims[-1] → visual_dim
    Activations: ReLU between hidden layers, sigmoid × 360 for hue (index 0),
    sigmoid for saturation/brightness/motion/texture (indices 1–4).
    """

    def __init__(self, config: CrossModalConfig) -> None:
        super().__init__()
        dims = [config.latent_dim, *config.hidden_dims, config.visual_dim]
        layers: list[nn.Module] = []
        for in_dim, out_dim in zip(dims[:-2], dims[1:-1]):
            layers.extend([nn.Linear(in_dim, out_dim), nn.ReLU()])
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.network = nn.Sequential(*layers)

    def forward(self, z: Tensor) -> Tensor:
        """z: (batch, latent_dim) → (batch, visual_dim).

        Output layout: [hue (0–360), saturation (0–1), brightness (0–1),
        motion (0–1), texture (0–1)].
        """
        raw: Tensor = self.network(z)
        activated = torch.sigmoid(raw)
        hue = activated[:, :1] * 360.0
        rest = activated[:, 1:]
        return torch.cat([hue, rest], dim=1)


# --- Proxy target derivation ---


def _tokenise(text: str) -> set[str]:
    """Split comma- and space-separated label text into lowercase tokens."""
    return {w.strip().lower() for w in text.replace(",", " ").split() if w.strip()}


def _derive_hue(mood: str | None) -> float:
    """Warm moods → ~45°, cool moods → ~230°, neutral → ~120°."""
    if not mood:
        return 120.0
    words = _tokenise(mood)
    warm = sum(1 for w in words if w in _WARM_MOOD)
    cool = sum(1 for w in words if w in _COOL_MOOD)
    total = warm + cool
    if total == 0:
        return 120.0
    t = cool / total  # 0.0 = all warm, 1.0 = all cool
    return 45.0 + t * (230.0 - 45.0)


def _derive_saturation(energy: str | None) -> float:
    """High energy → ~0.85, low energy → ~0.3, mixed/unknown → ~0.55."""
    if not energy:
        return 0.55
    words = _tokenise(energy)
    high = any(w in _HIGH_ENERGY for w in words)
    low = any(w in _LOW_ENERGY for w in words)
    if high and not low:
        return 0.85
    if low and not high:
        return 0.3
    return 0.55


def _derive_brightness(melody: Melody) -> float:
    """Derive brightness from average note octave (register 3–6 → 0.0–1.0)."""
    octaves: list[int] = []
    for n in melody.notes:
        if n.note != "Rest":
            try:
                octaves.append(int(n.note[-1]))
            except ValueError:
                pass
    if not octaves:
        return 0.5
    avg = sum(octaves) / len(octaves)
    return max(0.0, min(1.0, (avg - 3.0) / 3.0))


def _derive_motion(movement: str | None) -> float:
    """Flowing/ascending → ~0.8, angular/steady → ~0.3, unknown → ~0.5."""
    if not movement:
        return 0.5
    words = _tokenise(movement)
    high = any(w in _HIGH_MOTION for w in words)
    low = any(w in _LOW_MOTION for w in words)
    if high and not low:
        return 0.8
    if low and not high:
        return 0.3
    return 0.5


def _derive_texture(rhythm: str | None, character: str | None) -> float:
    """Legato/smooth → ~0.2–0.3, staccato/bouncy → ~0.7–0.8, mixed → ~0.5."""
    combined = " ".join(x for x in [rhythm, character] if x)
    if not combined:
        return 0.5
    words = _tokenise(combined)
    smooth = sum(1 for w in words if w in _SMOOTH_TEXTURE)
    rough = sum(1 for w in words if w in _ROUGH_TEXTURE)
    total = smooth + rough
    if total == 0:
        return 0.5
    t = rough / total
    return 0.2 + t * 0.6  # maps [0.0, 1.0] rough fraction → [0.2, 0.8]


def _melody_to_visual(melody: Melody) -> VisualParams:
    a = melody.analysis
    return VisualParams(
        hue=_derive_hue(a.mood),
        saturation=_derive_saturation(a.energy),
        brightness=_derive_brightness(melody),
        motion=_derive_motion(a.movement),
        texture=_derive_texture(a.rhythm, a.character),
    )


def derive_visual_targets(melodies: list[Melody]) -> list[VisualParams]:
    """Derive proxy visual targets from melody analysis labels.

    Maps each Melody's analysis fields (mood, energy, movement, rhythm,
    character) to a VisualParams object using heuristic keyword rules.
    """
    return [_melody_to_visual(m) for m in melodies]


def visual_params_to_tensor(params: list[VisualParams]) -> Tensor:
    """Convert a list of VisualParams to a (N, 5) tensor.

    Column order: [hue, saturation, brightness, motion, texture].
    """
    rows = [
        [p.hue, p.saturation, p.brightness, p.motion, p.texture]
        for p in params
    ]
    return torch.tensor(rows, dtype=torch.float32)

import torch

from prism.schemas.melody import Analysis

LABEL_VOCAB: dict[str, list[str]] = {
    "mood": [
        "bright", "calm", "cheerful", "dark", "energetic",
        "frantic", "intense", "melancholy", "mysterious", "nostalgic",
        "playful", "rustic", "serene", "soulful", "wistful",
    ],
    "style": [
        "acoustic folk", "ambient", "atonal", "baroque", "baroque sprint",
        "blues", "chromatic", "cinematic", "classical", "dance",
        "dorian mode", "east asian", "fast", "folk", "harmonic minor",
        "impressionist", "jazz", "lullaby", "major key", "march",
        "meditative", "metal", "minor key", "mixolydian mode", "modern",
        "pentatonic major", "pentatonic minor", "presto", "reflective",
        "rock", "romantic", "slow", "zen",
    ],
    "energy": [
        "building", "calm and restrained", "fading", "frantic",
        "gentle", "intense", "moderate", "placid",
    ],
    "movement": [
        "arching", "ascending", "bouncing", "descending",
        "descending with pauses", "flowing", "static", "wandering",
    ],
    "character": [
        "aggressive", "bold", "delicate", "elegant",
        "playful", "rustic", "thoughtful", "timid",
    ],
    "imagery": [
        "ancient ruins", "autumn", "bamboo", "bare trees", "battle",
        "candle", "candles", "cathedral", "celebration", "chariot race",
        "chase", "cherry blossom", "children playing", "church bells",
        "countryside", "crossroads", "dance", "dark procession",
        "deep water", "delta roads", "dew", "drifting clouds", "drumming",
        "dusk", "electric storm", "empty church", "empty room",
        "evening light", "farewell", "fields", "fire", "fireflies",
        "fireworks", "fog", "folk festival", "forest", "forest path",
        "garden", "golden hour", "grey sky", "harvest", "harvest moon",
        "hills", "horizon", "iron", "jazz club", "labyrinth",
        "late night bar", "lost traveller", "machines", "masquerade ball",
        "mist", "mountain mist", "night", "old photograph", "old theatre",
        "open meadow", "parade", "porch", "rain", "rain on windows",
        "rising tide", "road", "shadows", "shore", "silence", "smoke",
        "speed", "spell", "stars", "still pond", "stone", "storm",
        "sunlight", "sunrise over sea", "tavern", "void", "water",
        "winter", "wolf",
    ],
    "rhythm": [
        "bouncy", "driving", "legato", "relaxed",
        "repetitive", "staccato", "syncopated",
    ],
}

_VOCAB_INDEX: dict[str, dict[str, int]] = {
    field: {term: i for i, term in enumerate(terms)}
    for field, terms in LABEL_VOCAB.items()
}

_TOTAL_DIMS = sum(len(v) for v in LABEL_VOCAB.values())


def encode_analysis(analysis: Analysis) -> torch.Tensor:
    """Multi-hot vector across all vocab terms. Comma-separated values each get their own bit."""
    vec = torch.zeros(_TOTAL_DIMS, dtype=torch.float32)
    offset = 0
    for field, terms in LABEL_VOCAB.items():
        value: str | None = getattr(analysis, field)
        if value is not None:
            index = _VOCAB_INDEX[field]
            for token in value.split(","):
                token = token.strip()
                if token in index:
                    vec[offset + index[token]] = 1.0
        offset += len(terms)
    return vec

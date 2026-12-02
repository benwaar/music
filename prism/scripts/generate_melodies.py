import json
import random
import re
from pathlib import Path

random.seed(42)

SCALES: dict[str, list[int]] = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "natural_minor": [0, 2, 3, 5, 7, 8, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
    "pentatonic_major": [0, 2, 4, 7, 9],
    "pentatonic_minor": [0, 3, 5, 7, 10],
    "chromatic": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    "blues": [0, 3, 5, 6, 7, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
}

CHROMATIC_NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

ENHARMONIC: dict[str, str] = {"Db": "C#", "Gb": "F#", "Cb": "B", "E#": "F", "B#": "C", "D#": "Eb", "G#": "Ab", "A#": "Bb"}

ROOTS = ["C", "D", "E", "F", "G", "A", "B", "F#", "Bb", "Eb", "Ab", "C#"]


def normalise_root(root: str) -> str:
    return ENHARMONIC.get(root, root)


def scale_pitches(root: str, scale: list[int], octaves: list[int]) -> list[str]:
    root_idx = CHROMATIC_NOTES.index(normalise_root(root))
    pitches = []
    for octave in octaves:
        for interval in scale:
            chromatic_idx = (root_idx + interval) % 12
            note_name = CHROMATIC_NOTES[chromatic_idx]
            midi_octave = octave + (root_idx + interval) // 12
            if 3 <= midi_octave <= 6:
                pitches.append(f"{note_name}{midi_octave}")
    return pitches


def beat_pool(energy: str) -> list[float]:
    if energy in ("frantic", "intense"):
        return [0.25, 0.25, 0.5, 0.5, 0.25]
    if energy in ("placid", "calm and restrained", "gentle"):
        return [1.0, 1.5, 2.0, 1.0, 1.0]
    if energy == "building":
        return [0.5, 0.5, 1.0, 1.0, 0.5]
    if energy == "fading":
        return [1.0, 1.5, 2.0, 2.0, 1.0]
    return [0.5, 1.0, 1.0, 0.5, 1.0]


def rest_probability(rhythm: str) -> float:
    return {
        "legato": 0.05,
        "staccato": 0.25,
        "bouncy": 0.15,
        "syncopated": 0.20,
        "relaxed": 0.10,
        "driving": 0.08,
        "repetitive": 0.05,
    }.get(rhythm, 0.10)


def movement_weights(movement: str, pos: int, length: int) -> list[float]:
    """Return [step_down, same, step_up, leap_up, leap_down] weights."""
    if movement == "ascending":
        return [0.05, 0.10, 0.50, 0.30, 0.05]
    if movement == "descending":
        return [0.50, 0.10, 0.05, 0.05, 0.30]
    if movement == "arching":
        progress = pos / max(length - 1, 1)
        up_w = 0.6 if progress < 0.5 else 0.1
        dn_w = 0.1 if progress < 0.5 else 0.6
        return [dn_w, 0.1, up_w, 0.1, 0.1]
    if movement == "bouncing":
        return [0.25, 0.1, 0.25, 0.20, 0.20]
    if movement == "static":
        return [0.10, 0.60, 0.10, 0.10, 0.10]
    return [0.20, 0.15, 0.20, 0.25, 0.20]


def pick_next_pitch(pitches: list[str], current_idx: int, movement: str, pos: int, length: int) -> int:
    weights = movement_weights(movement, pos, length)
    choices = {
        "step_down": max(0, current_idx - 1),
        "same": current_idx,
        "step_up": min(len(pitches) - 1, current_idx + 1),
        "leap_up": min(len(pitches) - 1, current_idx + random.randint(2, 4)),
        "leap_down": max(0, current_idx - random.randint(2, 4)),
    }
    keys = list(choices.keys())
    chosen_key = random.choices(keys, weights=weights)[0]
    return choices[chosen_key]


def generate_notes(
    pitches: list[str],
    n_notes: int,
    energy: str,
    movement: str,
    rhythm: str,
) -> list[dict]:
    beats = beat_pool(energy)
    rest_prob = rest_probability(rhythm)
    current_idx = random.randint(0, len(pitches) - 1)
    notes = []
    for i in range(n_notes):
        if random.random() < rest_prob and i > 0:
            notes.append({"note": "Rest", "beats": random.choice([0.25, 0.5])})
        else:
            current_idx = pick_next_pitch(pitches, current_idx, movement, i, n_notes)
            notes.append({"note": pitches[current_idx], "beats": random.choice(beats)})
    return notes


def slugify(title: str) -> str:
    title = title.lower()
    title = re.sub(r"[^a-z0-9]+", "-", title)
    return title.strip("-")


MELODY_SPECS: list[dict] = [
    # major / cheerful
    {"scale": "major", "root": "C", "octaves": [4, 5], "tempo": 120, "n_notes": 32,
     "analysis": {"mood": "cheerful, bright", "style": "major key, folk", "energy": "moderate",
                  "movement": "ascending", "character": "playful", "imagery": "forest, sunlight", "rhythm": "bouncy"},
     "title": "Bright Folk Dance in C"},
    {"scale": "major", "root": "G", "octaves": [4, 5], "tempo": 100, "n_notes": 28,
     "analysis": {"mood": "cheerful", "style": "major key", "energy": "moderate",
                  "movement": "flowing", "character": "bold", "imagery": "open meadow", "rhythm": "relaxed"},
     "title": "Open Meadow Stroll in G"},
    {"scale": "major", "root": "D", "octaves": [4, 5], "tempo": 140, "n_notes": 40,
     "analysis": {"mood": "cheerful, energetic", "style": "major key, dance", "energy": "intense",
                  "movement": "bouncing", "character": "playful", "imagery": "celebration", "rhythm": "driving"},
     "title": "Festive Dance in D"},
    {"scale": "major", "root": "F", "octaves": [4, 5], "tempo": 76, "n_notes": 24,
     "analysis": {"mood": "serene", "style": "major key, lullaby", "energy": "gentle",
                  "movement": "flowing", "character": "delicate", "imagery": "evening light", "rhythm": "legato"},
     "title": "Evening Lullaby in F"},
    {"scale": "major", "root": "A", "octaves": [4, 5], "tempo": 110, "n_notes": 30,
     "analysis": {"mood": "nostalgic", "style": "major key, folk", "energy": "moderate",
                  "movement": "arching", "character": "rustic", "imagery": "countryside", "rhythm": "relaxed"},
     "title": "Rustic Nostalgia in A"},
    # natural minor / melancholy / dark
    {"scale": "natural_minor", "root": "D", "octaves": [3, 4], "tempo": 72, "n_notes": 30,
     "analysis": {"mood": "melancholy", "style": "minor key", "energy": "calm and restrained",
                  "movement": "wandering", "character": "thoughtful", "imagery": "rain, autumn", "rhythm": "legato"},
     "title": "Minor Key Wandering in D"},
    {"scale": "natural_minor", "root": "A", "octaves": [3, 4], "tempo": 68, "n_notes": 28,
     "analysis": {"mood": "wistful", "style": "minor key, folk", "energy": "placid",
                  "movement": "descending", "character": "timid", "imagery": "fog, shore", "rhythm": "relaxed"},
     "title": "Wistful Shore in A Minor"},
    {"scale": "natural_minor", "root": "E", "octaves": [3, 4], "tempo": 65, "n_notes": 26,
     "analysis": {"mood": "melancholy", "style": "minor key", "energy": "fading",
                  "movement": "descending", "character": "thoughtful", "imagery": "dusk, candles", "rhythm": "legato"},
     "title": "Fading Dusk in E Minor"},
    {"scale": "natural_minor", "root": "G", "octaves": [3, 4], "tempo": 80, "n_notes": 32,
     "analysis": {"mood": "mysterious", "style": "minor key", "energy": "moderate",
                  "movement": "wandering", "character": "timid", "imagery": "forest path, shadows", "rhythm": "syncopated"},
     "title": "Forest Path Mystery in G Minor"},
    {"scale": "natural_minor", "root": "B", "octaves": [3, 4], "tempo": 90, "n_notes": 35,
     "analysis": {"mood": "dark", "style": "minor key", "energy": "moderate",
                  "movement": "descending", "character": "aggressive", "imagery": "storm", "rhythm": "driving"},
     "title": "Storm Descent in B Minor"},
    # harmonic minor / mysterious / dark
    {"scale": "harmonic_minor", "root": "C", "octaves": [3, 4], "tempo": 78, "n_notes": 30,
     "analysis": {"mood": "mysterious", "style": "harmonic minor", "energy": "moderate",
                  "movement": "wandering", "character": "elegant", "imagery": "night, stars", "rhythm": "syncopated"},
     "title": "Harmonic Night in C Minor"},
    {"scale": "harmonic_minor", "root": "F#", "octaves": [3, 4], "tempo": 70, "n_notes": 28,
     "analysis": {"mood": "dark, mysterious", "style": "harmonic minor", "energy": "calm and restrained",
                  "movement": "arching", "character": "elegant", "imagery": "ancient ruins", "rhythm": "legato"},
     "title": "Ancient Ruins in F# Minor"},
    {"scale": "harmonic_minor", "root": "Bb", "octaves": [3, 4], "tempo": 88, "n_notes": 32,
     "analysis": {"mood": "nostalgic, dark", "style": "harmonic minor", "energy": "moderate",
                  "movement": "flowing", "character": "thoughtful", "imagery": "old theatre", "rhythm": "relaxed"},
     "title": "Old Theatre Reverie in Bb Minor"},
    # pentatonic major / playful / serene
    {"scale": "pentatonic_major", "root": "C", "octaves": [4, 5], "tempo": 116, "n_notes": 36,
     "analysis": {"mood": "cheerful, playful", "style": "pentatonic major", "energy": "moderate",
                  "movement": "bouncing", "character": "playful", "imagery": "children playing", "rhythm": "bouncy"},
     "title": "Bright Pentatonic Dance"},
    {"scale": "pentatonic_major", "root": "G", "octaves": [4, 5], "tempo": 90, "n_notes": 28,
     "analysis": {"mood": "serene", "style": "pentatonic major, east asian", "energy": "placid",
                  "movement": "flowing", "character": "delicate", "imagery": "bamboo, water", "rhythm": "legato"},
     "title": "Bamboo Water Flow in G"},
    {"scale": "pentatonic_major", "root": "F", "octaves": [4, 5], "tempo": 100, "n_notes": 30,
     "analysis": {"mood": "nostalgic", "style": "pentatonic major, folk", "energy": "gentle",
                  "movement": "arching", "character": "rustic", "imagery": "harvest, fields", "rhythm": "relaxed"},
     "title": "Harvest Field Song in F"},
    {"scale": "pentatonic_major", "root": "D", "octaves": [4, 5], "tempo": 150, "n_notes": 44,
     "analysis": {"mood": "energetic", "style": "pentatonic major, dance", "energy": "frantic",
                  "movement": "ascending", "character": "bold", "imagery": "fire, drumming", "rhythm": "driving"},
     "title": "Fire Dance Pentatonic in D"},
    # pentatonic minor / blues / soulful
    {"scale": "pentatonic_minor", "root": "A", "octaves": [3, 4], "tempo": 85, "n_notes": 32,
     "analysis": {"mood": "wistful, soulful", "style": "pentatonic minor, blues", "energy": "moderate",
                  "movement": "wandering", "character": "thoughtful", "imagery": "delta roads", "rhythm": "syncopated"},
     "title": "Delta Road Lament in A"},
    {"scale": "pentatonic_minor", "root": "E", "octaves": [3, 4], "tempo": 100, "n_notes": 36,
     "analysis": {"mood": "melancholy", "style": "pentatonic minor", "energy": "moderate",
                  "movement": "descending", "character": "timid", "imagery": "empty room", "rhythm": "relaxed"},
     "title": "Empty Room in E Minor Pentatonic"},
    {"scale": "pentatonic_minor", "root": "G", "octaves": [3, 4], "tempo": 130, "n_notes": 40,
     "analysis": {"mood": "dark, energetic", "style": "pentatonic minor, rock", "energy": "intense",
                  "movement": "bouncing", "character": "aggressive", "imagery": "electric storm", "rhythm": "driving"},
     "title": "Electric Storm Riff in G"},
    # blues scale
    {"scale": "blues", "root": "C", "octaves": [3, 4], "tempo": 92, "n_notes": 34,
     "analysis": {"mood": "melancholy, soulful", "style": "blues", "energy": "moderate",
                  "movement": "wandering", "character": "thoughtful", "imagery": "late night bar", "rhythm": "syncopated"},
     "title": "Late Night Blues in C"},
    {"scale": "blues", "root": "G", "octaves": [3, 4], "tempo": 110, "n_notes": 38,
     "analysis": {"mood": "wistful", "style": "blues", "energy": "moderate",
                  "movement": "arching", "character": "rustic", "imagery": "porch, fireflies", "rhythm": "bouncy"},
     "title": "Porch Blues in G"},
    {"scale": "blues", "root": "A", "octaves": [3, 4], "tempo": 76, "n_notes": 28,
     "analysis": {"mood": "dark, melancholy", "style": "blues, slow", "energy": "calm and restrained",
                  "movement": "descending", "character": "timid", "imagery": "grey sky", "rhythm": "legato"},
     "title": "Slow Blues Under Grey Sky in A"},
    # dorian / modal
    {"scale": "dorian", "root": "D", "octaves": [3, 4], "tempo": 100, "n_notes": 32,
     "analysis": {"mood": "mysterious, serene", "style": "dorian mode", "energy": "moderate",
                  "movement": "flowing", "character": "elegant", "imagery": "cathedral, stone", "rhythm": "relaxed"},
     "title": "Dorian Cathedral in D"},
    {"scale": "dorian", "root": "G", "octaves": [4, 5], "tempo": 120, "n_notes": 36,
     "analysis": {"mood": "energetic", "style": "dorian mode, dance", "energy": "building",
                  "movement": "ascending", "character": "bold", "imagery": "folk festival", "rhythm": "bouncy"},
     "title": "Dorian Festival Dance in G"},
    {"scale": "dorian", "root": "A", "octaves": [3, 4], "tempo": 72, "n_notes": 28,
     "analysis": {"mood": "wistful, nostalgic", "style": "dorian mode, folk", "energy": "gentle",
                  "movement": "wandering", "character": "rustic", "imagery": "mist, hills", "rhythm": "legato"},
     "title": "Misty Hills Dorian in A"},
    # mixolydian / modal
    {"scale": "mixolydian", "root": "G", "octaves": [4, 5], "tempo": 112, "n_notes": 34,
     "analysis": {"mood": "cheerful, rustic", "style": "mixolydian mode, folk", "energy": "moderate",
                  "movement": "bouncing", "character": "rustic", "imagery": "tavern, dance", "rhythm": "bouncy"},
     "title": "Tavern Jig Mixolydian in G"},
    {"scale": "mixolydian", "root": "C", "octaves": [4, 5], "tempo": 96, "n_notes": 30,
     "analysis": {"mood": "nostalgic", "style": "mixolydian mode", "energy": "moderate",
                  "movement": "arching", "character": "thoughtful", "imagery": "golden hour", "rhythm": "relaxed"},
     "title": "Golden Hour Mixolydian in C"},
    {"scale": "mixolydian", "root": "F", "octaves": [4, 5], "tempo": 128, "n_notes": 40,
     "analysis": {"mood": "energetic", "style": "mixolydian mode, rock", "energy": "intense",
                  "movement": "ascending", "character": "bold", "imagery": "road, horizon", "rhythm": "driving"},
     "title": "Road to Horizon Mixolydian in F"},
    # chromatic / atonal / experimental
    {"scale": "chromatic", "root": "C", "octaves": [4, 5], "tempo": 80, "n_notes": 30,
     "analysis": {"mood": "mysterious", "style": "chromatic, atonal", "energy": "moderate",
                  "movement": "wandering", "character": "timid", "imagery": "labyrinth", "rhythm": "syncopated"},
     "title": "Chromatic Labyrinth in C"},
    {"scale": "chromatic", "root": "F#", "octaves": [4, 5], "tempo": 60, "n_notes": 24,
     "analysis": {"mood": "dark, mysterious", "style": "chromatic", "energy": "calm and restrained",
                  "movement": "static", "character": "timid", "imagery": "void, silence", "rhythm": "legato"},
     "title": "Chromatic Void in F#"},
    {"scale": "chromatic", "root": "Eb", "octaves": [4, 5], "tempo": 170, "n_notes": 50,
     "analysis": {"mood": "energetic, frantic", "style": "chromatic, modern", "energy": "frantic",
                  "movement": "bouncing", "character": "aggressive", "imagery": "machines, speed", "rhythm": "staccato"},
     "title": "Chromatic Machine Frenzy in Eb"},
    # more major / diverse keys
    {"scale": "major", "root": "Eb", "octaves": [4, 5], "tempo": 88, "n_notes": 28,
     "analysis": {"mood": "serene", "style": "major key, classical", "energy": "gentle",
                  "movement": "flowing", "character": "elegant", "imagery": "garden, dew", "rhythm": "legato"},
     "title": "Garden at Dawn in Eb"},
    {"scale": "major", "root": "B", "octaves": [4, 5], "tempo": 132, "n_notes": 38,
     "analysis": {"mood": "cheerful, playful", "style": "major key, baroque", "energy": "intense",
                  "movement": "ascending", "character": "bold", "imagery": "church bells", "rhythm": "staccato"},
     "title": "Baroque Bell Dance in B"},
    {"scale": "major", "root": "Ab", "octaves": [4, 5], "tempo": 69, "n_notes": 22,
     "analysis": {"mood": "serene, nostalgic", "style": "major key, romantic", "energy": "placid",
                  "movement": "arching", "character": "delicate", "imagery": "old photograph", "rhythm": "relaxed"},
     "title": "Old Photograph in Ab"},
    {"scale": "major", "root": "Db", "octaves": [4, 5], "tempo": 104, "n_notes": 32,
     "analysis": {"mood": "nostalgic", "style": "major key, impressionist", "energy": "moderate",
                  "movement": "flowing", "character": "delicate", "imagery": "rain on windows", "rhythm": "legato"},
     "title": "Rain on Windows in Db"},
    # more minor / moods
    {"scale": "natural_minor", "root": "C", "octaves": [3, 4], "tempo": 160, "n_notes": 48,
     "analysis": {"mood": "dark, intense", "style": "minor key, metal", "energy": "frantic",
                  "movement": "bouncing", "character": "aggressive", "imagery": "battle, iron", "rhythm": "driving"},
     "title": "Iron Battle March in C Minor"},
    {"scale": "natural_minor", "root": "F", "octaves": [3, 4], "tempo": 62, "n_notes": 24,
     "analysis": {"mood": "melancholy, calm", "style": "minor key, ambient", "energy": "placid",
                  "movement": "static", "character": "thoughtful", "imagery": "empty church", "rhythm": "legato"},
     "title": "Empty Church Ambient in F Minor"},
    {"scale": "harmonic_minor", "root": "E", "octaves": [3, 4], "tempo": 94, "n_notes": 34,
     "analysis": {"mood": "mysterious, dark", "style": "harmonic minor", "energy": "building",
                  "movement": "ascending", "character": "bold", "imagery": "spell, candle", "rhythm": "syncopated"},
     "title": "Rising Spell in E Minor"},
    {"scale": "harmonic_minor", "root": "G", "octaves": [3, 4], "tempo": 118, "n_notes": 36,
     "analysis": {"mood": "nostalgic, mysterious", "style": "harmonic minor, dance", "energy": "intense",
                  "movement": "bouncing", "character": "elegant", "imagery": "masquerade ball", "rhythm": "bouncy"},
     "title": "Masquerade in G Minor"},
    # slow calm / peaceful
    {"scale": "major", "root": "E", "octaves": [4, 5], "tempo": 63, "n_notes": 20,
     "analysis": {"mood": "serene", "style": "major key, meditative", "energy": "placid",
                  "movement": "static", "character": "delicate", "imagery": "still pond", "rhythm": "legato"},
     "title": "Still Pond Meditation in E"},
    {"scale": "pentatonic_major", "root": "A", "octaves": [4, 5], "tempo": 58, "n_notes": 18,
     "analysis": {"mood": "serene, calm", "style": "pentatonic major, zen", "energy": "placid",
                  "movement": "flowing", "character": "delicate", "imagery": "mountain mist", "rhythm": "legato"},
     "title": "Mountain Mist Pentatonic in A"},
    # fast energetic
    {"scale": "major", "root": "C", "octaves": [4, 5], "tempo": 175, "n_notes": 56,
     "analysis": {"mood": "energetic", "style": "major key, baroque sprint", "energy": "frantic",
                  "movement": "ascending", "character": "bold", "imagery": "chariot race", "rhythm": "staccato"},
     "title": "Chariot Race Major in C"},
    {"scale": "dorian", "root": "E", "octaves": [4, 5], "tempo": 158, "n_notes": 50,
     "analysis": {"mood": "energetic, dark", "style": "dorian mode, fast", "energy": "frantic",
                  "movement": "bouncing", "character": "aggressive", "imagery": "wolf, chase", "rhythm": "driving"},
     "title": "Wolf Chase Dorian in E"},
    # staccato / repetitive / driven
    {"scale": "major", "root": "G", "octaves": [4, 5], "tempo": 142, "n_notes": 44,
     "analysis": {"mood": "cheerful, energetic", "style": "major key, march", "energy": "intense",
                  "movement": "ascending", "character": "bold", "imagery": "parade", "rhythm": "staccato"},
     "title": "Victory Parade in G"},
    {"scale": "natural_minor", "root": "D", "octaves": [4, 5], "tempo": 138, "n_notes": 44,
     "analysis": {"mood": "dark, intense", "style": "minor key, march", "energy": "intense",
                  "movement": "bouncing", "character": "aggressive", "imagery": "dark procession", "rhythm": "repetitive"},
     "title": "Dark Procession March in D"},
    # wandering / arching / special movement
    {"scale": "dorian", "root": "C", "octaves": [3, 4], "tempo": 86, "n_notes": 32,
     "analysis": {"mood": "wistful, mysterious", "style": "dorian mode", "energy": "moderate",
                  "movement": "wandering", "character": "timid", "imagery": "lost traveller", "rhythm": "syncopated"},
     "title": "Lost Traveller in C Dorian"},
    {"scale": "natural_minor", "root": "Bb", "octaves": [3, 4], "tempo": 74, "n_notes": 28,
     "analysis": {"mood": "nostalgic", "style": "minor key, folk", "energy": "fading",
                  "movement": "arching", "character": "rustic", "imagery": "farewell, harvest moon", "rhythm": "relaxed"},
     "title": "Harvest Moon Farewell in Bb Minor"},
    # building / climaxing
    {"scale": "harmonic_minor", "root": "D", "octaves": [3, 4, 5], "tempo": 108, "n_notes": 50,
     "analysis": {"mood": "mysterious, intense", "style": "harmonic minor, cinematic", "energy": "building",
                  "movement": "ascending", "character": "bold", "imagery": "rising tide", "rhythm": "driving"},
     "title": "Rising Tide Harmonic in D"},
    {"scale": "major", "root": "F", "octaves": [3, 4, 5], "tempo": 96, "n_notes": 46,
     "analysis": {"mood": "nostalgic, serene", "style": "major key, romantic", "energy": "building",
                  "movement": "arching", "character": "elegant", "imagery": "sunrise over sea", "rhythm": "legato"},
     "title": "Sunrise Over Sea in F"},
    # minor with syncopation
    {"scale": "blues", "root": "D", "octaves": [3, 4], "tempo": 98, "n_notes": 36,
     "analysis": {"mood": "wistful, soulful", "style": "blues", "energy": "moderate",
                  "movement": "wandering", "character": "thoughtful", "imagery": "crossroads", "rhythm": "syncopated"},
     "title": "Crossroads Blues in D"},
    {"scale": "pentatonic_minor", "root": "C", "octaves": [3, 4], "tempo": 88, "n_notes": 32,
     "analysis": {"mood": "melancholy", "style": "pentatonic minor, folk", "energy": "gentle",
                  "movement": "descending", "character": "timid", "imagery": "winter, bare trees", "rhythm": "relaxed"},
     "title": "Winter Descent in C Minor Pentatonic"},
    # extra to hit 55+
    {"scale": "major", "root": "A", "octaves": [4, 5], "tempo": 155, "n_notes": 48,
     "analysis": {"mood": "cheerful, playful", "style": "major key, presto", "energy": "frantic",
                  "movement": "bouncing", "character": "playful", "imagery": "fireworks", "rhythm": "staccato"},
     "title": "Fireworks Presto in A"},
    {"scale": "mixolydian", "root": "D", "octaves": [4, 5], "tempo": 85, "n_notes": 28,
     "analysis": {"mood": "nostalgic, calm", "style": "mixolydian mode, ambient", "energy": "calm and restrained",
                  "movement": "flowing", "character": "thoughtful", "imagery": "drifting clouds", "rhythm": "legato"},
     "title": "Drifting Clouds Mixolydian in D"},
    {"scale": "chromatic", "root": "G", "octaves": [4, 5], "tempo": 105, "n_notes": 36,
     "analysis": {"mood": "mysterious", "style": "chromatic, jazz", "energy": "moderate",
                  "movement": "wandering", "character": "elegant", "imagery": "jazz club, smoke", "rhythm": "syncopated"},
     "title": "Chromatic Jazz Club in G"},
    {"scale": "natural_minor", "root": "Ab", "octaves": [3, 4], "tempo": 55, "n_notes": 20,
     "analysis": {"mood": "dark, serene", "style": "minor key, ambient", "energy": "placid",
                  "movement": "static", "character": "delicate", "imagery": "deep water", "rhythm": "legato"},
     "title": "Deep Water Drone in Ab Minor"},
    {"scale": "pentatonic_major", "root": "E", "octaves": [4, 5], "tempo": 118, "n_notes": 34,
     "analysis": {"mood": "serene, cheerful", "style": "pentatonic major, east asian", "energy": "moderate",
                  "movement": "flowing", "character": "delicate", "imagery": "cherry blossom", "rhythm": "relaxed"},
     "title": "Cherry Blossom Pentatonic in E"},
]


def generate_melody(spec: dict) -> dict:
    pitches = scale_pitches(spec["root"], SCALES[spec["scale"]], spec["octaves"])
    if not pitches:
        pitches = scale_pitches("C", SCALES["major"], [4, 5])
    notes = generate_notes(
        pitches,
        spec["n_notes"],
        spec["analysis"].get("energy", "moderate"),
        spec["analysis"].get("movement", "flowing"),
        spec["analysis"].get("rhythm", "relaxed"),
    )
    return {
        "title": spec["title"],
        "tempo": spec["tempo"],
        "analysis": spec["analysis"],
        "notes": notes,
    }


def main() -> None:
    out_dir = Path(__file__).parent.parent / "data" / "melodies"
    out_dir.mkdir(parents=True, exist_ok=True)

    generated = 0
    for spec in MELODY_SPECS:
        melody = generate_melody(spec)
        slug = slugify(spec["title"])
        path = out_dir / f"{slug}.json"
        path.write_text(json.dumps(melody, indent=2))
        generated += 1

    print(f"Generated {generated} melodies in {out_dir}")


if __name__ == "__main__":
    main()

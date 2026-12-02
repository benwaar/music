# Phase 2 — Data Augmentation for Music

## What it is

Data augmentation is a technique to artificially expand a training dataset by applying label-preserving transformations to existing examples. The goal is to give the model more variety, reduce overfitting, and teach it which properties are essential vs. incidental.

For music, two transformations are particularly natural:
- **Transposition** — shift all pitches up or down by some number of semitones. A melody is structurally the same whether it is in C major or D major; a model should learn the *shape* of a melody, not the specific pitches.
- **Tempo scaling** — stretch or compress beat durations. A melody played 10% faster has the same rhythmic character; a model should learn proportional rhythmic patterns.

Both preserve the analysis labels (mood, style, energy) because those describe the character of the piece — not the key or tempo.

---

## How it works in this project

`prism/data/augment.py` has three functions.

**Transpose** — converts each note to MIDI integer, adds the offset, clamps to C3–B6, converts back:

```python
def transpose(melody: Melody, semitones: int) -> Melody:
    for n in melody.notes:
        if n.note == "Rest":
            new_notes.append(n)   # Rests don't transpose
        else:
            shifted = max(MIDI_MIN, min(MIDI_MAX, NOTE_TO_MIDI[n.note] + semitones))
            new_notes.append(Note(note=_MIDI_TO_NOTE[shifted], beats=n.beats))
```

The clamp to `[48, 95]` (C3–B6) keeps notes in the range the encoder was trained on. The title is updated (`"+3st"`) so augmented copies can be identified.

**Tempo scale** — scales all beat durations and adjusts the tempo BPM inversely:

```python
def tempo_scale(melody: Melody, factor: float) -> Melody:
    new_notes = [Note(note=n.note, beats=n.beats * factor) for n in melody.notes]
    clamped_tempo = max(40, min(300, round(melody.tempo / factor)))
```

Beat durations scale *up* (slower) when `factor > 1`; tempo BPM scales *down* proportionally so the metadata stays consistent. BPM is clamped to `[40, 300]` — musically sensible limits.

**Augment corpus** — applies random transforms to each original melody:

```python
def augment_dataset(melodies, config: AugmentConfig) -> list[Melody]:
    rng = random.Random(config.seed)   # deterministic
    for melody in melodies:
        for _ in range(config.augmentations_per_melody):
            semitones = rng.randint(-config.max_transpose, config.max_transpose)
            factor = rng.uniform(1.0 / config.max_tempo_factor, config.max_tempo_factor)
            result.append(tempo_scale(transpose(melody, semitones), factor))
```

Using a seeded `random.Random` (not global `random`) makes augmentation deterministic across runs and avoids polluting global state.

---

## Comparison to alternatives

| Technique | Domain | Notes |
|-----------|--------|-------|
| **Transposition** | Music | Natural, preserves structure |
| **Tempo scaling** | Music | Natural, preserves rhythm |
| Noise injection | General | Less interpretable for music |
| Mixup | General / audio | Blends examples; not meaningful for symbolic music |
| Time-stretching | Audio | For raw waveforms, not note sequences |

Transposition and tempo scaling work well here because the data is **symbolic** (note names and durations), not raw audio — the operations are exact and label-preserving.

---

## Key takeaways

- Augmentation multiplies dataset size without collecting new data — from 59 melodies to hundreds.
- **Label-preserving** means the analysis labels (mood, style…) stay valid after the transform.
- Transpositions use MIDI integers as an intermediate representation so arithmetic is easy.
- Tempo scaling adjusts beat durations *and* BPM — keeping them consistent prevents corrupted metadata.
- Seed the RNG per-run (`random.Random(seed)`) for reproducibility; don't rely on global state.

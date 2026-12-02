# Phase 1 — Tensor Encoding: From Music to Numbers

## The problem

A neural network can't read "F#4 for 1.5 beats". It needs numbers — specifically, tensors (multi-dimensional arrays of floats). The encoder's job is to convert validated melody data into tensors without losing information.

Prism encodes two things: **note sequences** (the melody itself) and **analysis labels** (what the melody sounds like).

---

## Note encoding: pitch + duration

Each note becomes a pair of numbers: `[MIDI_pitch, beats]`.

**MIDI pitch** is a standard integer encoding where middle C (C4) = 60, and each semitone adds 1:

```
C4 = 60, C#4 = 61, D4 = 62, ..., B4 = 71, C5 = 72
```

The encoder builds a lookup dictionary for all pitches from C3 (48) to B6 (95). Flats map to their enharmonic sharps: Bb5 → A#5 → 82.

Rest gets a sentinel value of -1 — it's not a pitch, but the model still needs to represent silence.

```python
NOTE_TO_MIDI: dict[str, int] = {"Rest": -1}
for octave in range(3, 7):
    base = 48 + (octave - 3) * 12  # C3 = 48
    for i, name in enumerate(CHROMATIC):
        NOTE_TO_MIDI[f"{name}{octave}"] = base + i
```

**Output shape:** a melody with N notes becomes an `(N, 2)` tensor:

```
[[60.0, 1.0],   # C4 for 1 beat
 [64.0, 0.5],   # E4 for half a beat
 [-1.0, 2.0],   # Rest for 2 beats
 [67.0, 1.5]]   # G4 for 1.5 beats
```

Column 0 is pitch (or -1). Column 1 is duration in beats. Both are float32 because PyTorch works in floats.

---

## Pad and truncate: fixed-length sequences

Neural networks need fixed-size inputs. Melodies vary from 10 to 56 notes, but the model needs every input to be the same length (`max_seq_len`, default 128).

- **Short melodies** get zero-padded: `[0.0, 0.0]` rows appended. The model learns that `[0, 0]` means "nothing here".
- **Long melodies** get truncated: only the first `max_seq_len` notes are kept.

```python
def pad_or_truncate(tensor: torch.Tensor, max_len: int) -> torch.Tensor:
    n = tensor.shape[0]
    if n >= max_len:
        return tensor[:max_len]
    padding = torch.zeros(max_len - n, 2, dtype=tensor.dtype)
    return torch.cat([tensor, padding], dim=0)
```

This is a common pattern in sequence modelling. Later phases may add attention masks to let the model distinguish real notes from padding.

---

## Label encoding: multi-hot vectors

Each melody has 7 analysis dimensions (mood, style, energy, movement, character, imagery, rhythm). Each dimension has a vocabulary of known terms.

A **multi-hot vector** has one position per vocab term across all dimensions. A `1.0` means "this term applies", `0.0` means it doesn't.

```
mood:       [cheerful, calm, melancholy, mysterious, serene, ...]
style:      [acoustic folk, minor key, reflective, major key, ...]
energy:     [placid, calm and restrained, frantic, building, ...]
...
```

All vocabularies are concatenated into one flat vector. With ~55 total terms, the label vector is length 55.

**Comma-separated values** get split and each term gets its own bit:

```
mood: "cheerful, bright"  →  cheerful=1, bright=1 (if in vocab)
```

Unknown terms are silently skipped — the vocab is a fixed set, and not every melody uses every term. This is intentional: the multi-hot representation is lossy for rare labels but captures the common patterns the model needs.

```python
def encode_analysis(analysis: Analysis) -> torch.Tensor:
    vec = torch.zeros(TOTAL_DIMS, dtype=torch.float32)
    offset = 0
    for field, terms in LABEL_VOCAB.items():
        value = getattr(analysis, field)
        if value is not None:
            for token in value.split(","):
                token = token.strip()
                if token in index:
                    vec[offset + index[token]] = 1.0
        offset += len(terms)
    return vec
```

---

## Three encoding strategies

| Data | Encoding | Why |
|------|----------|-----|
| Pitch (C4, F#4) | Integer (MIDI) | Preserves interval relationships — C4→D4 is the same distance as D4→E4 |
| Duration (beats) | Float | Continuous value, no need to discretise |
| Analysis labels | Multi-hot vector | Multiple labels per dimension, sparse and fixed-size |

**Pitch as integer** matters because the model can learn that "up by 2 semitones" is the same musical interval regardless of starting note. If pitches were one-hot (separate bin per note), the model couldn't generalise intervals.

**Labels as multi-hot** matters because a melody can be both "cheerful" and "energetic" simultaneously. One-hot would force a single label per dimension.

---

## Key takeaways

- **MIDI pitch preserves musical distance.** The integer encoding means the model can learn intervals (differences between notes), not just individual pitches.
- **Pad/truncate gives fixed-size inputs.** Every melody becomes the same tensor shape, which is what batched training needs.
- **Multi-hot labels handle multiple tags per dimension.** A melody that's "cheerful, bright" lights up both bits.
- **Rest = -1 is a sentinel.** It's outside the MIDI range (0–127), so the model can distinguish silence from low notes.

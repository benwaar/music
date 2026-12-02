# Griffin-Lim Algorithm

## What it is

A mel spectrogram throws away phase information — it only records energy per frequency band, not whether the sine waves in each band are aligned or misaligned. Phase is needed to reconstruct a waveform from a spectrogram.

Griffin-Lim is an iterative algorithm that estimates the missing phase. It alternates between:
1. Converting the magnitude spectrogram to a waveform (using the current phase estimate).
2. Converting that waveform back to a spectrogram and replacing its magnitudes with the original target magnitudes.

Each iteration produces a phase estimate that is more consistent with the target magnitudes. After enough iterations, the reconstructed audio sounds coherent — though it still has a characteristic "phasiness" or "buzzy" quality compared to the original.

## How it works in this project

`bloom/data/vocoder.py` reconstructs audio in three steps:

**Step 1 — Denormalise** (`denormalise_spectrogram`): Convert from [-1, 1] back to dB scale using the dataset-wide min/max stored in `metadata.json`.

```
S_db = (S_norm + 1.0) / 2.0 * (global_max - global_min) + global_min
```

**Step 2 — Invert the mel filterbank** (`mel_to_audio`): librosa's `mel_to_stft` multiplies the pseudo-inverse of the mel filterbank matrix, recovering an approximate linear-frequency magnitude spectrogram. This step is also lossy — 128 mel bins map back to 1025 linear bins, so there is ambiguity.

**Step 3 — Griffin-Lim** (`librosa.griffinlim`): Runs for `n_iter=64` iterations (the default). Each iteration refines the phase estimate. 32 iterations gives rough audio; 64 is a good quality/speed trade-off; 128+ gives diminishing returns.

The entry point for most callers is `spectrogram_to_audio`, which accepts a normalised tensor or numpy array and handles both squeeze and dtype conversion automatically.

## Comparisons

| Vocoder | Phase info | Quality | Speed |
|---|---|---|---|
| **Griffin-Lim** | Estimated iteratively | Phasey, adequate | Fast (~0.1s for 64 iters) |
| WaveNet / WaveGlow | Learned from data | Near-perfect | Slow (WaveNet) or fast (WaveGlow) |
| HiFi-GAN | Learned from data | Near-perfect | Very fast |
| iSTFT (ground truth phase) | Perfect (cheating) | Perfect | Instant |

Griffin-Lim is used here because it needs no training — it is a purely mathematical reconstruction that works on any spectrogram. For a GAN study project it is the right tool: simple, dependency-free, and good enough to hear whether the generator is producing plausible audio.

## Key takeaways

- Griffin-Lim is the inverse operation of the spectrogram pipeline. It enables listening to generator output without a separate neural vocoder.
- The mel-to-linear inversion step (pseudo-inverse filterbank) introduces smearing — high frequencies are ambiguous. This is unavoidable with 128 mel bins.
- `n_iter=64` is a practical default. More iterations sharpen phase coherence but with diminishing returns beyond ~64.
- Output quality is capped by both the mel filterbank inversion and the phase estimation — it will always sound slightly phasier than the original. For the GAN training purpose (judging spectrogram quality), this is fine.
- The same `SR`, `N_FFT`, `HOP_LENGTH`, `N_MELS` constants must be used in both the forward (audio → spectrogram) and inverse (spectrogram → audio) directions, or the output will be garbage.

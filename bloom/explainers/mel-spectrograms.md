# Mel Spectrograms

## What it is

A spectrogram is a 2D image of sound: time on the x-axis, frequency on the y-axis, brightness = energy.

A **mel spectrogram** is a spectrogram where the y-axis uses the **mel scale** instead of linear Hz. The mel scale compresses high frequencies and expands low frequencies — mirroring how human hearing works. We hear the difference between 100 Hz and 200 Hz much more clearly than between 10,000 Hz and 10,100 Hz (even though both are 100 Hz apart).

The result is a 2D array where every cell represents how much energy is in a given frequency band at a given moment in time. It is a lossy representation — phase information is discarded — but it captures the perceptual content of sound in a compact, image-like form that CNNs can process.

## How it works in this project

`bloom/data/spectrograms.py` builds spectrograms with four constants chosen to match the drift dataset:

```
SR = 22050        # sample rate — 22,050 samples per second of audio
N_FFT = 2048      # FFT window size — each frame covers ~93ms of audio
HOP_LENGTH = 512  # frames advance every 512 samples (~23ms)
N_MELS = 128      # number of mel frequency bins (height of the image)
```

The pipeline in `SpectrogramDataset.__getitem__` does three things:

1. **Short-time Fourier transform** (inside `librosa.feature.melspectrogram`) — split the audio into overlapping windows of N_FFT samples, compute the frequency content of each window. This gives a linear-frequency spectrogram.
2. **Mel filterbank** — sum energy across triangular filters spaced on the mel scale, reducing from N_FFT//2+1 = 1025 linear bins down to 128 mel bins.
3. **dB conversion + normalisation** — `librosa.power_to_db` converts energy to decibels (log scale), then the values are linearly scaled to [-1, 1] using dataset-wide min/max statistics stored in `metadata.json`.

Output shape: `(1, 128, T)` where T is the number of time frames. The model uses `SPEC_SIZE=128` time frames, so spectrograms are square: `(1, 128, 128)`.

## Comparisons

| Representation | Phase info | Size | Perceptual quality |
|---|---|---|---|
| Raw waveform | Yes | Very large | Direct but hard for CNNs |
| Linear spectrogram | No | Large | Wastes capacity on inaudible high freqs |
| **Mel spectrogram** | No | Compact | Matches human perception |
| MFCC | No | Tiny | Great for classification, poor for reconstruction |

We chose mel spectrograms because they are compact enough to fit in a 128x128 image, perceptually meaningful, and reversible (approximately) via Griffin-Lim.

## Key takeaways

- N_FFT=2048 and SR=22050 means each FFT window covers ~93ms. Smaller N_FFT = better time resolution but coarser frequency resolution.
- HOP_LENGTH=512 means frames overlap heavily (75% overlap). This is standard for audio — it smooths the time axis.
- N_MELS=128 matches the spatial height so the output is square, which suits the Conv architectures.
- The [-1, 1] normalisation is essential — Tanh outputs from the generator also land in [-1, 1], so the distributions match at training time.
- These exact constants are shared with the drift project, making spectrograms compatible across both repos.

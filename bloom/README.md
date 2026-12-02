# Bloom

Learn GAN techniques by translating between chiptune chip types (SID ↔ AY ↔ MOD ↔ VGM) — then study how those same ideas apply to synthetic tabular data generation.

## What we're learning

Bloom is a two-stage study project. Stage 1 uses audio (a forgiving, visual domain) to build GAN intuition. Stage 2 explores tabular GANs on safe datasets. The goal is to understand the techniques well enough to inform future synthetic-data work in finance — that work happens elsewhere, not here.

### Stage 1: Audio GANs

| Concept | What | Why it matters |
|---------|------|----------------|
| **GAN fundamentals** | Generator/discriminator training, mode collapse, Wasserstein loss | Foundation for all GAN variants |
| **Domain translation** | CycleGAN (unpaired) and pix2pix (paired) architectures | Same concept maps regions/markets in finance |
| **Style transfer** | Learning what makes a chip type sound the way it does | Capturing statistical "style" of real data |
| **Spectrogram manipulation** | Builds on drift's spectrogram pipeline | 2D tensor processing, shared with time-series |

### Stage 2: Tabular GANs

| Concept | What | Why it matters |
|---------|------|----------------|
| **Conditional GAN (cGAN)** | Generator conditioned on class labels or column values | CTGAN is built on conditional generation |
| **Mixed-type handling** | Categoricals + continuous columns in one model | Financial data is always mixed-type |
| **Mode-specific normalisation** | CTGAN's approach to multi-modal continuous distributions | Key technique for realistic tabular synthesis |
| **VAE-GAN hybrid** | Combining VAE (from Prism) + GAN for tabular data | T-VAE-GAN produces best-in-class synthetic tables |
| **Synthetic data evaluation** | Statistical similarity, ML utility, privacy metrics | How to know if synthetic data is good enough |

### Learning progression

```
signal-hunt  → spectrograms as images, CNN/RNN on audio
drift        → generative models (diffusion), noise → signal, spectrogram pipeline
Prism        → VAE, latent spaces, sampling, generation quality
Bloom        → GANs (audio first, then tabular), conditional generation, evaluation
Sim spike    → Apply to synthetic fund data (trades, positions, NAVs, edge cases)
```

## Audio domain translation

Translate between chip sound architectures — each chip type (SID, AY, MOD, VGM) has a distinct sonic character, like different art styles. Treat spectrograms as images and learn to map from one chip domain to another. Same CycleGAN concepts as any domain translation task, using data we already have from drift (54k segments across 4 chip types).

### Approach

**CycleGAN (unpaired)** is the practical starting point:
- Use drift's 54k spectrogram segments, already split by chip type
- Pick two chip types with distinct characters (e.g. SID ↔ MOD)
- No matching pairs needed — the model learns the domain mapping

**pix2pix (paired)** if we can build matching data:
- Same melody rendered through different chip emulators
- Cleaner results, harder data collection

### Data from Drift

Drift's spectrogram pipeline provides everything for Stage 1:
- 54k segments across SID, AY, MOD/XM, VGM (rebuilt via download scripts)
- 128-bin mel spectrograms, normalised to [-1, 1]
- Train/val/test splits, balanced across chip types
- Griffin-Lim vocoder for spectrogram → audio reconstruction

## Stack

- Python, PyTorch
- Spectrogram processing: librosa / torchaudio (reuse drift's pipeline)
- GAN architectures: CycleGAN, pix2pix, CTGAN, CTAB-GAN
- Audio reconstruction: Griffin-Lim (from drift)
- Tabular synthesis: sdv (Synthetic Data Vault), ctgan
- Evaluation: sdmetrics, table-evaluator

## Why this matters for finance

The techniques studied here map directly to problems in fund management and banking. This project doesn't tackle those problems — it builds the understanding needed to:

- **Synthetic data generation** — GANs producing realistic transaction tables for testing, training, and compliance (CTGAN, CTAB-GAN)
- **Stress testing** — generating realistic extreme market scenarios that haven't occurred historically
- **Data augmentation** — rare events like fraud and defaults are hard to train on; GANs create more examples
- **Domain adaptation** — models trained on one market or region translated to another, same CycleGAN concept with different domains
- **Privacy-safe sharing** — synthetic data that preserves statistical properties without leaking real records

## Sibling Projects

| Project | ML Domain | What Bloom inherits |
|---------|-----------|---------------------|
| signal-hunt | CNN, RNN, audio classification | Spectrogram processing, audio-as-image |
| drift | Diffusion models, U-Net | **54k spectrogram segments, mel-spec pipeline, Griffin-Lim vocoder** |
| prism | Autoencoder/VAE, cross-modal learning | VAE for the VAE-GAN hybrid, conditioning labels (159-dim) |
| chant | LoRA fine-tuning | Conditional generation concepts |
| beepers | 1-bit synthesis | Chip engine used by drift's render pipeline |

## Claude Code skills

This project uses Claude Code with custom skills for session execution (`/next`), session tidying (`/setup`), and training (`/train`). The skills define workflows as prompt-based instructions — which means Claude can and does ignore them when completion bias kicks in.

For notes on where this breaks down and when to build your own agent instead, see [explainers/own-agents.md](explainers/own-agents.md).

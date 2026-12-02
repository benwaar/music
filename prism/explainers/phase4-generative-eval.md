# Phase 4 — Evaluating Generative Models

## What it is

Evaluating a discriminative model (classifier, regressor) is straightforward — you have ground-truth labels and you measure agreement. Evaluating a *generative* model is harder because there's no single right answer. A generated melody can't be "correct", only plausible, structured, and varied. This session uses three complementary measurements to get a rounded picture.

## The three measurements

### 1. Reconstruction accuracy

Can the model reproduce what it was given? Encode a known melody to its latent mean `mu`, decode back, compare.

From `scripts/reconstruction.py`:

```python
# Encode: use mu for deterministic reconstruction (no sampling noise)
mu, _log_var = model.encoder(x)
reconstructed = model.decoder(mu)

# Compare active (non-padding) timesteps
orig_pitch = orig_active[:, 0].round()
recon_pitch = recon_active[:, 0].round()
pitch_match = (orig_pitch == recon_pitch).float().mean().item()

dur_diff = (orig_active[:, 1] - recon_active[:, 1]).abs()
dur_match = (dur_diff <= _DUR_TOL).float().mean().item()
```

**Why use `mu` and not sample `z`?** Sampling adds stochastic noise — using the mean gives deterministic, best-case reconstruction, isolating encoder/decoder quality from the reparameterisation trick's randomness.

**Tolerances matter.** Pitch is checked within 1 semitone (`_PITCH_TOL = 1.0`), duration within half a beat (`_DUR_TOL = 0.5`). An exact-match metric would be too strict — a generated pitch of 60.3 for a true 60 is perceptually the same note.

**What it tells you.** High reconstruction accuracy means the encoder captures the input faithfully and the decoder can invert it. Low accuracy means information is lost in the bottleneck, or the decoder hasn't learned the mapping.

### 2. Generation quality vs corpus baseline

Can the model generate novel, musically coherent melodies from random latent vectors?

From `scripts/generate_samples.py`:

```python
# Sample from the prior N(0, 1) — not from an encoded melody
z = torch.randn(_N_SAMPLES, _LATENT_DIM)
decoded = model.decoder(z)

# Score each decoded melody with the music theory validator
ms: MelodyScore = score_melody(melody)
```

The score from `score_melody` measures tonal clarity, proportion of in-scale notes, stepwise motion, and pitch range — a heuristic for music-theory coherence. The mean generated score is then compared to `corpus_quality.json`'s mean.

**Why compare to corpus baseline?** If generated samples score near the corpus mean, the model has learned the statistical structure of real melodies. If they score much lower, it's producing noise. If they score higher, the scorer might be rewarding pathological regularity (e.g. a monotone melody scores 100% in-scale).

**What "sampling from N(0,1)" means.** The VAE is trained so the latent distribution approximates a standard normal. At inference, you skip the encoder entirely and draw directly from that prior. Valid outputs depend on how well training enforced this — a poorly trained VAE will produce degenerate sequences for most random z.

### 3. Interpolation smoothness

Does the latent space encode meaningful structure, or is it arbitrary?

From `scripts/interpolate.py`:

```python
# Cosine similarity between consecutive decoded steps
def _cosine_similarity(z1, z2):
    dot = torch.dot(z1, z2).item()
    norm = (z1.norm() * z2.norm()).item()
    return dot / norm if norm > 0 else 0.0

smoothness = _smoothness_score(decoded_steps)
```

A smooth interpolation (cosine similarity > 0.9 between adjacent steps) means the decoder varies gradually — turning one melody slowly into another. A rough interpolation (sudden drops below 0.7) means the decoder's output collapses or jumps at some point in latent space.

**Why three contrasting pairs?** One semantic pair (bright/flowing vs melancholic/angular), one energy pair (medium vs low), one random control. If the semantic pairs interpolate more smoothly than the random control, the latent space encodes those dimensions in a structured way.

## What the combination tells you

| Measurement | High score means | Low score means |
|---|---|---|
| Reconstruction accuracy | Encoder/decoder work correctly | Bottleneck too narrow, or underfitting |
| Generation quality vs corpus | Model learned melodic structure | Prior not matched, or model memorised |
| Interpolation smoothness | Latent space is semantically organised | Latent space is arbitrary / decoder collapsed |

A model can score well on reconstruction but poorly on generation (encoder works, prior wasn't enforced). It can generate plausible melodies but interpolate roughly (decoder is learned but latent geometry is chaotic). All three together give a fuller picture of whether the VAE is actually doing what it's supposed to.

## Key takeaways

- Reconstruction is a sanity check: use `mu`, not sampled `z`.
- Generation quality measures whether the prior is matched — the core VAE promise.
- Interpolation smoothness reveals latent space geometry — the thing that makes VAEs useful for creative tasks.
- Always compare generated quality to a corpus baseline, not to an absolute threshold.
- For music, heuristic theory scorers are imperfect — high scores can indicate boring regularity. Use alongside listening tests.

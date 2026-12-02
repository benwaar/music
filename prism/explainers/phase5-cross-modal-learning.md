# Phase 5 — Cross-Modal Learning

## What it is

Cross-modal learning trains a model to map representations from one modality (audio, text, images) to another. Instead of learning within a single domain, the network learns the relationships *between* domains — so something measured in one space can predict or generate something in a completely different space.

Classic examples: CLIP (images ↔ text captions), speech-to-face synthesis, or EEG-to-image decoding. The key idea is that different modalities of the same underlying thing should share some structure — a bright, energetic melody and a warm, saturated colour palette are both expressions of the same emotional quality.

---

## How it works in this project

Prism maps audio (melody latent vectors) → visual (colour/motion parameters). The pipeline has three stages:

**Stage 1 — Encode to latent space.** The frozen VAE encoder converts each melody note sequence to a 32-dimensional latent vector `mu`. This is the audio representation.

**Stage 2 — Cross-modal head.** A small MLP (`CrossModalHead` in `prism/models/cross_modal.py`) maps latent vectors to 5 visual parameters: hue, saturation, brightness, motion, texture.

```python
class CrossModalHead(nn.Module):
    def forward(self, z: Tensor) -> Tensor:
        raw = self.network(z)              # (batch, 5) raw logits
        activated = torch.sigmoid(raw)
        hue = activated[:, :1] * 360.0    # 0–360°
        rest = activated[:, 1:]            # 0–1 each
        return torch.cat([hue, rest], dim=1)
```

**Stage 3 — Training signal.** The head is trained against proxy visual targets derived from the melody's metadata labels (see `explainers/phase5-proxy-targets.md`).

The evaluation (`scripts/evaluate_cross_modal.py`) checks whether the learned mapping is meaningful by computing Pearson correlation between the head's predictions and the proxy targets — and by plotting predicted hues against mood labels to see whether bright melodies get warm colours and melancholic ones get cool colours.

---

## Why this modality pairing

Melody metadata (mood, energy, movement, rhythm) describes perceptual qualities that have natural visual analogies:

| Audio concept | Visual parameter |
|---|---|
| Mood (warm/cool) | Hue |
| Energy level | Saturation |
| Register/pitch height | Brightness |
| Movement (flowing/angular) | Motion score |
| Legato vs staccato | Texture score |

These are not arbitrary — they reflect well-studied cross-modal correspondences (the "bouba/kiki" effect, synesthesia research, music-colour studies).

---

## Comparison to alternatives

| Approach | Supervision | Limitation |
|---|---|---|
| Rule-based mapping | None (hand-coded) | No learning, rigid, no generalisation |
| **Cross-modal head (this project)** | Proxy targets from metadata | Supervision quality limited by label quality |
| Contrastive learning (CLIP-style) | Paired examples | Needs large aligned datasets |
| Generative cross-modal (diffusion) | Paired examples | Very data-hungry, overkill for 59 melodies |

For a small labelled corpus, the cross-modal head with proxy targets is the right fit: it learns from the structure already present in the metadata without needing hand-paired audio-image pairs.

---

## Key takeaways

- Cross-modal learning finds shared structure between different modalities of the same underlying experience.
- The architecture is simple: a trained encoder for each modality, then a head that maps one latent space to the other.
- Evaluation checks whether the cross-modal relationships are semantically meaningful — not just that the loss went down.
- Pearson correlation between predicted and proxy targets is a lightweight sanity check; structured plots (mood vs hue scatter) give qualitative confirmation.
- With only 59 melodies, the signal is noisy — but the approach scales cleanly to larger corpora.

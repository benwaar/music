# Phase 2 — Latent Space, Interpolation, and t-SNE

## What it is

The **latent space** is the compressed representation a VAE learns — a low-dimensional coordinate system where every melody maps to a point (or region). Instead of 32 × 2 raw note values, each melody becomes a 32-dimensional vector `z`. Similar melodies cluster nearby; different ones are far apart — in theory.

What makes a VAE latent space useful is **continuity**: because the KL term regularises encodings toward `N(0, 1)`, nearby points decode to similar outputs. You can walk smoothly from one melody to another by moving `z` linearly between their encodings.

**t-SNE** (t-Distributed Stochastic Neighbour Embedding) is a visualisation technique that collapses high-dimensional data to 2D while preserving local neighbourhood structure. It is not a training technique — only used for analysis after training.

---

## How it works in this project

Three functions in `prism/viz/latent.py` cover the full workflow.

**Encode the corpus** — run all melodies through the encoder and collect their `mu` vectors (the mean of each encoding):

```python
def encode_corpus(model: MelodyVAE, dataset: MelodyDataset) -> np.ndarray:
    for notes, _ in loader:
        mu, _ = model.encoder(notes)
        mus.append(mu.cpu().numpy())
    return np.concatenate(mus, axis=0)   # (n_melodies, latent_dim)
```

`mu` is used rather than a sampled `z` — it is the deterministic centre of each melody's region, giving stable positions for visualisation.

**Visualise with t-SNE** — project to 2D and colour by a label dimension:

```python
tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
xy = tsne.fit_transform(embeddings)   # (n, 2)
scatter = ax.scatter(xy[:, 0], xy[:, 1], c=labels, cmap="viridis")
```

Perplexity is clamped to `min(30, n_samples - 1)` because t-SNE requires perplexity < dataset size — important for a small corpus.

**Interpolate** — walk linearly between two latent points and decode each step:

```python
def interpolate(model, z1, z2, steps) -> list[Tensor]:
    for i in range(steps):
        t = i / max(steps - 1, 1)
        z = (1.0 - t) * z1 + t * z2          # linear blend
        decoded = model.decoder(z.unsqueeze(0))
        result.append(decoded.squeeze(0))
```

At `t=0` you get the decoded version of `z1`; at `t=1` you get `z2`; steps in between are "in-between" melodies.

---

## Comparison to alternatives

| Technique | Purpose | Trade-offs |
|-----------|---------|-----------|
| **t-SNE** | 2D cluster visualisation | Non-linear, slow on large datasets, can distort global distances |
| PCA | 2D linear projection | Fast, preserves global structure, loses local clusters |
| UMAP | 2D visualisation | Faster than t-SNE, better global structure, another dependency |

t-SNE is the standard choice for understanding cluster structure in latent spaces — it is very good at revealing whether similar melodies have grouped together.

---

## Key takeaways

- The latent space is a learned coordinate system; similar inputs should sit near each other after training.
- Use `mu` (not sampled `z`) for visualisation and interpolation — it is the stable centre of each encoding.
- t-SNE is a *post-hoc analysis tool*, not part of training; run it after training to audit what the model learned.
- Linear interpolation in latent space works because VAE training (via KL) ensures the space between points is well-defined.
- Perplexity must be less than the number of samples — always clamp for small datasets.

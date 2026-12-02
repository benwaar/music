# Phase 4 — t-SNE in Practice

## What it is

The `phase2-latent-space.md` explainer covers how t-SNE works (perplexity, attractive/repulsive forces, 2D projection). This explainer covers what happens when you actually run it on a real trained VAE with a messy corpus — the practical issues that theory doesn't warn you about.

## How it works in this project

`scripts/visualise_latent.py` does four things: load the checkpoint, encode every melody to its latent mean, build label arrays for colouring, and produce one scatter plot per semantic dimension.

**Encoding the corpus:**

```python
embeddings = encode_corpus(model, dataset)  # shape: (n_melodies, 32)
```

Each melody becomes a 32-dimensional vector via the encoder's `mu` output (no sampling — we want stable, deterministic positions). t-SNE then projects these 32D points into 2D for plotting.

**Label mismatch problem.** The imported corpus uses simplified auto-labels (`bright`, `melancholic`, `low`, `medium`, `flowing`, `angular`) that don't match the full `LABEL_VOCAB` terms used in the multi-hot encoding. Rather than trying to map through the vocab, the script builds its own direct string→int mappings:

```python
_MOOD_MAP: dict[str, float] = {"bright": 0.0, "melancholic": 1.0}
_ENERGY_MAP: dict[str, float] = {"low": 0.0, "medium": 1.0, "high": 2.0}
_MOVEMENT_MAP: dict[str, float] = {"moderate": 0.0, "angular": 1.0, "flowing": 2.0}
```

This is a deliberate workaround, not a design. The right long-term fix is to normalise corpus labels to match LABEL_VOCAB before training.

**Absent label dimensions.** Style/key data is completely absent in this corpus. Rather than plot an empty dimension, the script uses tempo (bpm) as a continuous proxy, normalised to [0, 1]:

```python
key_vals = (tempos - t_min) / max(t_max - t_min, 1.0)
```

This is explicitly labelled in the plot as "tempo proxy" — it doesn't claim to show key/mode structure.

## What to look for in the plots

After running, you get four PNGs. How to read them:

**Colour gradients or islands** mean the VAE has captured that semantic dimension in the latent space. Melodies of one type cluster together, and their 2D projection shows colour separation.

**Uniform or random colour distribution** means the VAE has not encoded that dimension as a separable structure. This can mean:
- The corpus labels aren't reliable.
- The dimension isn't present in enough melodies (low coverage).
- The model found other structure more important (KL pressure compressed this dimension away).

**Coverage check.** The script prints this before plotting:

```python
def _assess_clustering(label_vals, dim_name):
    known = label_vals[label_vals >= 0]
    coverage = 100.0 * len(known) / max(len(label_vals), 1)
    print(f"  {dim_name}: {len(unique)} distinct values, {coverage:.0f}% melodies have label")
```

A dimension with 30% coverage will produce a sparse, noisy scatter. Don't over-interpret structure in sparse plots.

## t-SNE gotchas this run surfaced

**t-SNE positions are not distances.** Two nearby clusters in the 2D plot are not necessarily closer in latent space than two faraway ones. t-SNE preserves *local* structure (points close in 32D stay close in 2D) but distorts global distances. Don't read meaning into the absolute coordinates or the gaps between clusters.

**t-SNE is stochastic.** Running `encode_corpus + plot_latent_2d` twice with the same data produces different 2D layouts. The clusters are real; their positions and orientations are not. Set a fixed `random_state` in the t-SNE call to make plots reproducible across runs.

**Small corpus.** 59 melodies (after any augmentation filtering) is small for t-SNE. With fewer than ~100 points, perplexity defaults may need tuning — a perplexity above n/3 gives meaningless results.

## Comparison: t-SNE vs PCA for this use case

| | t-SNE | PCA |
|---|---|---|
| Preserves | Local neighbourhood | Global variance |
| Good for | Finding clusters | Identifying dominant axes |
| Stochastic | Yes — different each run | No — deterministic |
| Scales to high dim | Yes (via intermediate PCA) | Yes |
| Interpretable axes | No — axes are meaningless | Yes — first PC = max variance |

For a 32D latent space, t-SNE is better for spotting whether semantic groups cluster. PCA is better if you want to know *which latent dimensions* carry the most variation — useful for understanding what the model learned.

## Key takeaways

- Encode to `mu`, not sampled `z` — deterministic positions give stable plots.
- Always check label coverage before reading anything into a sparse dimension.
- Label mismatches between corpus and training vocab require their own mapping layer.
- t-SNE positions are relative, not absolute — clusters are real, coordinates are not.
- For small corpora (< 100 points), consider PCA or UMAP instead.
- A uniform scatter doesn't mean the model failed — it may mean the label isn't encoded, or the label data is unreliable.

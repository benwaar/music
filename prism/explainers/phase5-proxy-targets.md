# Phase 5 — Proxy Targets and Surrogate Supervision

## What it is

Proxy targets (also called surrogate targets or pseudo-labels) are training labels you *derive* from available data when you don't have ground-truth annotations for what you actually want to predict.

The core problem: you want to train a model to predict Y, but you only have X, and X is related to Y but isn't exactly Y. A proxy is a heuristic function `f(X) → Ŷ` that produces approximate labels good enough to give the model a learning signal.

This is common in cross-modal settings where paired ground-truth is expensive or impossible to collect — e.g., you want to map audio to colour, but nobody has sat down and labelled "this melody should be hue 220°".

---

## How it works in this project

The melody corpus has rich metadata labels (`mood`, `energy`, `movement`, `rhythm`, `character`) but no visual parameter labels. `derive_visual_targets` in `prism/models/cross_modal.py` turns those text labels into 5-dimensional visual targets using keyword matching:

```python
def _derive_hue(mood: str | None) -> float:
    """Warm moods → ~45°, cool moods → ~230°, neutral → ~120°."""
    words = _tokenise(mood)
    warm = sum(1 for w in words if w in _WARM_MOOD)
    cool = sum(1 for w in words if w in _COOL_MOOD)
    t = cool / (warm + cool)          # 0.0 = all warm, 1.0 = all cool
    return 45.0 + t * (230.0 - 45.0)
```

Each parameter has its own derivation rule:

| Visual param | Source field(s) | Rule |
|---|---|---|
| Hue | `mood` | Warm/cool keyword voting → angle 45–230° |
| Saturation | `energy` | High/low keyword match → 0.3–0.85 |
| Brightness | `notes` (pitch) | Average octave, normalised 3–6 → 0–1 |
| Motion | `movement` | Flowing/angular keyword match → 0.3–0.8 |
| Texture | `rhythm`, `character` | Legato/staccato keyword voting → 0.2–0.8 |

Notice that `brightness` is derived from the note data itself (pitch register), not metadata — this is a stronger proxy because it's computed rather than keyword-matched.

The targets are then used as the supervised signal for the cross-modal head:

```python
visual_targets = visual_params_to_tensor(derive_visual_targets(melodies))
loss = loss_fn(model(latent_vectors), visual_targets)
```

The model learns to reproduce these proxy values from the latent vectors — which forces it to learn the latent → visual structure encoded in the metadata.

---

## Limitations of proxy supervision

A proxy is only as good as the heuristics that generate it. In this project:

- Keyword sets are hand-curated and incomplete — a mood like "wistful" is in `_COOL_MOOD` but "nostalgic" isn't.
- The proxy is deterministic from metadata, so the model can only learn what the metadata expresses — it can't discover visual mappings the metadata labels don't capture.
- Because proxy targets come from the same metadata the model might also use indirectly (the VAE was trained on note sequences, not labels), evaluating by correlating predictions against proxies conflates "did the model learn the proxy function" with "is the mapping semantically meaningful".

The evaluation plots (mood vs hue scatter, energy vs saturation scatter in `scripts/evaluate_cross_modal.py`) are designed to catch this — they check directionality using the original discrete metadata labels, not the proxy values, providing a partially independent check.

---

## Comparison to alternatives

| Supervision type | Example | Requirement |
|---|---|---|
| Ground truth labels | Human-rated hue values per melody | Expensive, time-consuming |
| **Proxy/surrogate targets** | Keyword-derived hue from mood text | Cheap, requires rich metadata |
| Contrastive (no targets) | Pull melody/image closer in shared space | Requires paired (melody, image) examples |
| Self-supervised | Reconstruct augmented melody | No cross-modal signal at all |

Proxy targets sit between fully supervised (expensive) and fully self-supervised (no cross-modal signal). They're a pragmatic choice when you have rich metadata but no aligned pairs.

---

## Key takeaways

- A proxy target is a heuristic `f(metadata) → label` that substitutes for expensive ground-truth annotation.
- The quality ceiling of the trained model is bounded by proxy quality — a noisy proxy produces a noisy model.
- Keyword-vote proxies are interpretable: you can read the keyword sets and understand exactly what the model is being asked to learn.
- Evaluate against something other than the proxy targets to avoid circular validation — in this project, that means checking discrete mood/energy labels and directionality.
- Brightness is a stronger proxy than the others here because it's computed from note data (pitch register), not keyword-matched from free-text labels.

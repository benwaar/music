# Phase 5 — Frozen Encoder + Trainable Head

## What it is

Frozen encoder + trainable head is a transfer learning pattern where you:

1. Train a large model on task A until it learns good representations.
2. Freeze all its weights — no gradients, no updates.
3. Attach a small new network (the "head") on top.
4. Train only the head on task B.

The encoder acts as a fixed feature extractor. The head is the only thing that learns. This is how fine-tuning works in NLP (freeze BERT, train a classifier on top) and vision (freeze ResNet, train a linear probe).

---

## How it works in this project

The VAE encoder (`MelodyVAE.encoder`) was trained in Phase 2 to compress melodies into a 32-dimensional latent space. In Phase 5, that encoder becomes a frozen feature extractor for the cross-modal task.

**Step 1 — Load and freeze the VAE** (`scripts/train_cross_modal.py`):

```python
vae.load_state_dict(torch.load(_VAE_CHECKPOINT, weights_only=True))

# Freeze VAE — we only train the cross-modal head
for param in vae.parameters():
    param.requires_grad = False
```

Setting `requires_grad = False` on every VAE parameter means PyTorch will not compute gradients for them during `loss.backward()`. The optimizer only receives the head's parameters.

**Step 2 — Encode all melodies once** (not per epoch):

```python
vae.eval()
with torch.no_grad():
    mu, _ = vae.encoder(batch)   # (N, latent_dim)
```

Because the VAE is frozen, its outputs never change — so we encode the entire corpus to latent vectors once before the training loop starts. This is more efficient than re-encoding every epoch.

**Step 3 — Train the head** against proxy visual targets. The optimizer only holds references to `model.parameters()` where `model` is `CrossModalHead` — the VAE's weights never move.

---

## Why freeze the encoder

Several reasons to freeze rather than fine-tune everything:

**Preserve learned representations.** The VAE latent space was trained to encode musical structure. If you let the cross-modal loss update the VAE, it would distort that space to serve visual prediction — potentially destroying the structure you built in Phase 2.

**Avoid catastrophic forgetting.** When you train a network on a new task, gradients from the new loss can overwrite weights that encoded the old task. Freezing is a hard guarantee against this.

**Practical efficiency.** With 59 melodies and a small head (32 → 64 → 32 → 5), there's very little data. Fine-tuning the full VAE would be severely under-constrained — the head has far fewer parameters than the encoder and is much less likely to overfit.

**Separation of concerns.** The VAE checkpoint represents "how melodies sound"; the cross-modal checkpoint represents "how melodies look". Keeping them separate means you can retrain either independently.

---

## The frozen encoder as a fixed feature extractor

A frozen encoder is equivalent to a hand-crafted feature extractor — except the features were learned. In traditional ML you'd compute hand-crafted features (MFCCs, chroma vectors) and then train a classifier on top. Here the VAE plays the same role: it produces learned features (latent vectors), and the head is the classifier/regressor trained on top.

The difference is that learned features can capture structure that hand-crafted features miss, as long as the original training task was well-chosen. The VAE was trained to reconstruct melodies, so its latent space encodes whatever information is needed for reconstruction — which turns out to include mood and energy structure, as the cross-modal results show.

---

## Comparison to alternatives

| Strategy | Description | When to use |
|---|---|---|
| **Frozen encoder + trainable head** | Only the head learns | Small target dataset, want to preserve encoder |
| Full fine-tuning | All weights updated | Large target dataset, encoder may need adjustment |
| Linear probe | Head is a single linear layer, no non-linearity | Measuring how linearly separable the encoder's features are |
| Adapter layers | Small trainable inserts inside frozen layers | When slight encoder adjustment helps without full fine-tune |

A linear probe is a stricter version of this pattern — worth trying first to see how well the frozen latent space already encodes visual structure before adding non-linearities.

---

## Key takeaways

- Freeze an encoder by setting `param.requires_grad = False` for all its parameters; the optimizer then only updates the head.
- If the encoder is frozen, its outputs are deterministic — encode the full dataset once before the training loop, not every epoch.
- Freezing prevents catastrophic forgetting and preserves the structure built in an earlier training phase.
- With small data, a frozen encoder + small head is usually better than full fine-tuning — the head has far fewer degrees of freedom to overfit.
- The pattern separates concerns cleanly: encoder checkpoint = "representation of the domain"; head checkpoint = "task-specific mapping".

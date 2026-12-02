# CycleGAN and Cycle Consistency Loss

## What it is

CycleGAN translates images (or spectrograms) between two domains **without paired training data**. You don't need matching SID and MOD recordings of the same music. You just need a pile of SID spectrograms and a separate pile of MOD spectrograms.

The key insight: if you translate A→B and then B→A, you should get back roughly what you started with. That round-trip constraint — called **cycle consistency** — forces the generators to learn meaningful translations instead of random mappings.

## How it works in this project

There are two generators and two discriminators:

- `G_AB` (`bloom/models/cyclegan.py` — `Generator`): translates SID → MOD
- `G_BA` (`Generator`): translates MOD → SID
- `D_A` (`PatchDiscriminator`): judges whether a spectrogram looks like real SID
- `D_B` (`PatchDiscriminator`): judges whether a spectrogram looks like real MOD

The generator loss has three components (from `bloom/models/train_cyclegan.py`, the inner loop):

**1. Adversarial loss** — fool the discriminators:
```python
loss_adv_ab = adversarial_loss(d_b(fake_b), target_is_real=True)
loss_adv_ba = adversarial_loss(d_a(fake_a), target_is_real=True)
```

**2. Cycle consistency loss** — round-trip must reconstruct the original:
```python
rec_a = g_ba(fake_b)   # G_BA(G_AB(A)) should ≈ A
rec_b = g_ab(fake_a)   # G_AB(G_BA(B)) should ≈ B
loss_cycle = (cycle_consistency_loss(rec_a, real_a)
              + cycle_consistency_loss(rec_b, real_b)) * config.lambda_cycle
```
`lambda_cycle` defaults to 10.0 — cycle loss is weighted much more than adversarial.

**3. Identity loss** — if you feed a MOD spectrogram to `G_AB` (which is supposed to produce MOD), it should return it unchanged:
```python
ident_b = g_ab(real_b)   # G_AB(B) should ≈ B
loss_ident = (identity_loss(ident_b, real_b)
              + identity_loss(ident_a, real_a)) * config.lambda_identity
```
This prevents the generator from drifting the colour/intensity unnecessarily. `lambda_identity` defaults to 5.0.

## Comparisons

| | CycleGAN | Pix2pix |
|---|---|---|
| Data requirement | Unpaired | Paired (source+target per sample) |
| Generators | 2 (A→B and B→A) | 1 (source→target) |
| Key loss | Cycle consistency | L1 reconstruction |
| Use case here | SID ↔ MOD (no matching pairs) | Would need aligned recordings |

## Key takeaways

- CycleGAN enables domain translation without paired data — the round-trip cycle enforces structure.
- Two forward passes per step (A→B→A and B→A→B) — roughly double the compute of pix2pix.
- `lambda_cycle` (10.0) dominates; it stops the generator from collapsing or mode-dropping.
- Identity loss (5.0) is optional but helps preserve timbre when input is already in the target domain.
- Cycle consistency is an L1 loss in pixel/spectrogram space — it encourages accurate reconstruction, not just perceptual similarity.

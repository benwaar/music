# PatchGAN Discriminator (NxN Grid vs Single Scalar)

## What it is

A standard GAN discriminator outputs a **single scalar** — real (1) or fake (0) for the whole image.

A PatchGAN discriminator outputs an **NxN grid of scores** — each grid cell votes real/fake for a local patch of the input. The final loss averages across all patches.

The idea: local texture and frequency patterns are what distinguish chip sound types. You don't need a global "is this plausible" judgement — you need a "do these patches look like SID/MOD?" judgement. Patch-level feedback is more targeted and trains faster.

## How it works in this project

There are two PatchGAN variants in Bloom.

**CycleGAN** — `PatchDiscriminator` in `bloom/models/cyclegan.py`:
- Input: single spectrogram `(batch, 1, 128, 128)`
- Output: score grid `(batch, 1, N, N)` where N depends on depth
- 70×70 receptive field (classic PatchGAN configuration, `n_layers=3`)
- Judges whether a spectrogram looks like a real SID or MOD recording

```python
def forward(self, x: Tensor) -> Tensor:
    return self.net(x)  # → (batch, 1, N, N)
```

**Pix2pix** — `PatchGANDiscriminator` in `bloom/models/pix2pix.py`:
- Input: **pair** `(source, translated)` as 2 channels — the discriminator is *conditional*
- Output: score grid `(batch, 1, 14, 14)` for 128×128 input
- Judges whether the translated output is plausible *given the source*

```python
def forward(self, source: Tensor, target: Tensor) -> Tensor:
    paired = torch.cat([source, target], dim=1)  # (batch, 2, 128, 128)
    return self.conv(paired)  # → (batch, 1, 14, 14)
```

**Loss on patch grids** — `adversarial_loss` in `cyclegan.py` uses LSGAN (least-squares):
```python
target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
return nn.functional.mse_loss(pred, target)
```
MSE against 1 (real) or 0 (fake). PyTorch's `mse_loss` averages across all elements — including all NxN patch positions — automatically.

## Comparisons

| | Single-output discriminator | PatchGAN |
|---|---|---|
| Output | Scalar (1 value) | NxN grid |
| Receptive field | Full image | 70×70 or 32×32 patch |
| Training signal | One gradient per image | NxN gradients per image |
| Good for | Global plausibility | Local texture and style |
| CycleGAN | — | 70×70 PatchGAN |
| Pix2pix | — | 14×14 patches (128px input) |

The pix2pix discriminator takes 2 input channels (source + target) while the CycleGAN discriminator takes 1. The 2-channel version knows whether the output "matches" the source; the 1-channel version only knows whether output looks real in isolation.

## Key takeaways

- PatchGAN outputs a spatial grid, not a scalar. Loss averages over all patch scores.
- Each output cell covers a fixed receptive field in the input — 70×70 pixels for the classic 3-layer version.
- No fully-connected layers — the network is fully convolutional. Runs efficiently on any input size.
- Pix2pix's discriminator is conditional: it sees both source and output. CycleGAN's sees one spectrogram.
- LSGAN (MSE loss) is used here rather than BCE. It's more stable — saturating sigmoid gradients aren't a problem.

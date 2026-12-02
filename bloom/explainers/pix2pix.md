# Pix2pix and Paired Image Translation

## What it is

Pix2pix translates an image in domain A directly to domain B using **paired training data** — for each source sample you need a matching ground-truth target.

Where CycleGAN says "here are two separate piles of data, figure it out", pix2pix says "here is sample X in domain A, here is what it should look like in domain B — learn that mapping directly."

The result: pix2pix tends to produce sharper, more accurate translations when pairs exist. The direct supervision is a strong signal.

## How it works in this project

The model is in `bloom/models/pix2pix.py`.

**Generator** — `UNetGenerator`: takes a source spectrogram `(batch, 1, 128, 128)` and outputs a translated spectrogram of the same shape.

**Discriminator** — `PatchGANDiscriminator`: takes the **pair** `(source, translated)` as a 2-channel input. It doesn't just ask "is this real?" — it asks "does this output match this input?" That's what makes it *conditional*.

```python
def forward(self, source: Tensor, target: Tensor) -> Tensor:
    paired = torch.cat([source, target], dim=1)  # (batch, 2, 128, 128)
    return self.conv(paired)
```

The training loss in `bloom/models/train_pix2pix.py` combines:
- **Adversarial loss** — fool the discriminator into thinking the output is real
- **L1 reconstruction loss** — directly penalise pixel-level differences from the ground truth target

L1 is weighted by `lambda_l1` (default 100.0) — the reconstruction signal is much stronger than adversarial. Without it, pix2pix just learns to fool the discriminator, not produce accurate outputs.

## Comparisons

| | Pix2pix | CycleGAN |
|---|---|---|
| Data | Paired | Unpaired |
| Loss | Adversarial + L1 | Adversarial + cycle + identity |
| Generator | 1 (U-Net) | 2 (ResNet × 2) |
| Discriminator input | Pair (source, target) | Single spectrogram |
| Precision | Higher (direct supervision) | Lower but no pairing needed |

**Paired vs unpaired in Bloom's context:** SID and MOD chip sounds come from different games and composers, so we don't have matched recordings. That's why CycleGAN is the main architecture. Pix2pix would only apply if we could synthesise the same MIDI through both sound chips.

## Key takeaways

- Pix2pix needs pairs — that's the trade-off for stronger supervision.
- The discriminator sees both source and output together (conditional GAN). It can tell if the output is plausible *given the input*.
- L1 at weight 100 dominates over adversarial — the GAN part adds sharpness and texture, the L1 provides structure.
- The U-Net generator preserves spatial structure via skip connections — important when input and output share the same time-frequency layout.
- Pix2pix often needs far fewer epochs than CycleGAN to converge, because L1 gives a dense training signal every step.

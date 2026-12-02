# ResNet Generator (Residual Blocks)

## What it is

A ResNet generator uses **residual blocks** as its core transformation unit. A residual block computes a small change (the residual) and adds it back to the input: `output = input + F(input)`.

The key idea: instead of learning a full mapping from scratch, each block learns *how to adjust* the input. When the right answer is "barely change this", the block can just learn `F(x) ≈ 0` and the skip connection passes `x` through unchanged.

This makes training deep networks much more stable — gradients flow through the skip connection even when the learned path is noisy.

## How it works in this project

`ResidualBlock` in `bloom/models/cyclegan.py`:

```python
def forward(self, x: Tensor) -> Tensor:
    return x + self.block(x)
```

`self.block` is two conv layers with InstanceNorm and ReLU. The `x +` is the skip. That's the entire residual block.

The full `Generator` in `cyclegan.py` has three phases:

1. **Downsampling** — two strided convs reduce spatial size from 128→64→32, increase channels from 1→64→128→256. Extracts features, compresses space.

2. **Residual transformation** — 9 `ResidualBlock` layers at 256 channels, 32×32 spatial. This is where domain translation happens. Each block makes a small adjustment; 9 stacked blocks compound into a large change.

3. **Upsampling** — two transposed convs restore spatial size from 32→64→128, reduce channels from 256→128→64→1.

The 9-block design is the standard for 128×128 inputs (the original paper uses 6 for 256×256 — more blocks compensate for smaller spatial size).

**Reflection padding** (`nn.ReflectionPad2d`) is used instead of zero padding — avoids border artefacts that zero padding creates in translated outputs.

**InstanceNorm** (not BatchNorm) normalises each sample independently. Important for style transfer: BatchNorm would average style statistics across the batch, mixing up different spectrograms. InstanceNorm keeps each spectrogram's statistics separate.

## Comparisons

| | ResNet Generator | U-Net Generator |
|---|---|---|
| Core unit | Residual block (additive skip) | Encoder-decoder with concat skips |
| Spatial compression | Yes (then restored) | Yes (then restored) |
| Skip connections | Within blocks only, same layer | Across encoder/decoder levels |
| Bottleneck spatial size | 32×32 (preserves more) | 1×1 (maximum compression) |
| Best for | Style/domain translation | Structural preservation |

## Key takeaways

- Residual blocks learn adjustments, not full mappings — `output = input + delta`. Easier to train.
- 9 blocks at 32×32 spatial is the standard CycleGAN recipe for 128×128 inputs.
- InstanceNorm (not BatchNorm) is deliberate — per-sample normalisation for style work.
- Reflection padding avoids the ringing artefacts you get with zero padding in image synthesis.
- The generator keeps spatial size at 32×32 during the residual phase — it's not a bottleneck like U-Net's 1×1. This means more spatial context is available to each block.

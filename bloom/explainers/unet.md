# U-Net Architecture (Encoder-Decoder with Skip Connections)

## What it is

A U-Net is an encoder-decoder network where the encoder path and decoder path are connected by **skip connections** — direct shortcuts that copy feature maps from each encoder level to the matching decoder level.

The name comes from the shape: encoder goes down (left side of the U), decoder goes up (right side), and the connections cross the middle.

The key benefit: the decoder gets both high-level abstract features (from the bottleneck) and low-level spatial details (from the skip connections). Without skips, an encoder-decoder can reconstruct the right general content but loses fine structure at the bottleneck.

## How it works in this project

`UNetGenerator` in `bloom/models/pix2pix.py` uses 7 encoder levels and 7 decoder levels for 128×128 spectrograms.

The forward pass in `UNetGenerator.forward` makes the skip connections explicit:

```python
# Encode — save every level
e1 = self.e1(x)   # (B, 64,  64, 64)
e2 = self.e2(e1)  # (B, 128, 32, 32)
...
e7 = self.e7(e6)  # (B, 512, 1,  1)   bottleneck

# Decode — concatenate skip from matching encoder level
d1 = self.d1(e7)
d2 = self.d2(torch.cat([d1, e6], 1))   # skip from e6
d3 = self.d3(torch.cat([d2, e5], 1))   # skip from e5
...
out = self.d7(torch.cat([d6, e1], 1))  # skip from e1
```

Each `torch.cat([d_n, e_n], 1)` doubles the channel count — that's why the decoder input channels are 1024 (512+512) for the first few levels. The decoder blocks in `_DecoderBlock` take this doubled channel count and project back down.

**Bottleneck** (`e7`): `(B, 512, 1, 1)` — the entire spectrogram compressed to a single spatial point. This is where domain translation happens. Everything "chip-type-specific" should be in this representation. The skip connections then reintroduce spatial structure on the way back up.

## Comparisons

| | U-Net | ResNet Generator (CycleGAN) |
|---|---|---|
| Shape | Encoder-decoder (symmetric) | Encode → transform → decode |
| Skip connections | Yes — every level | No (residual within blocks, not across encoder/decoder) |
| Bottleneck | Very small (1×1) | Keeps spatial size (32×32) |
| Best for | When output must structurally match input | When style is being translated |
| In Bloom | Pix2pix (paired, preserve layout) | CycleGAN (unpaired, translate style) |

The intuition: U-Net's skips ensure the output spectrogram has the same time-frequency skeleton as the input — only timbre is translated. The ResNet generator transforms the whole feature space more freely.

## Key takeaways

- Skip connections carry spatial detail across the bottleneck — the decoder doesn't have to re-learn structure from scratch.
- Dropout on the first 3 decoder blocks (`dropout=True` in `_DecoderBlock`) adds noise during training — acts as regularisation and forces the network not to rely too heavily on any one skip connection.
- The bottleneck (1×1) is the information bottleneck — only information that fits through it gets used for domain style. Everything else is routed through skips.
- U-Net was originally designed for biomedical segmentation (preserving exact spatial positions). The same property is useful here: preserve time-frequency structure, translate sound character.
- Input and output shapes are the same: `(B, 1, 128, 128)` in, `(B, 1, 128, 128)` out.

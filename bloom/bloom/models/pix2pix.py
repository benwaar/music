"""Pix2pix for paired spectrogram-to-spectrogram translation.

U-Net generator: encoder-decoder with skip connections for structure
preservation (time-frequency layout is kept, timbre is translated).

PatchGAN discriminator: classifies 14×14 patches as real/fake from
concatenated (source, translated) spectrogram pairs — conditioned on input.

Input/output spectrograms are (batch, 1, 128, 128). Values in [-1, 1].

References:
    Isola et al., "Image-to-Image Translation with Conditional Adversarial
    Networks" (2017). https://arxiv.org/abs/1611.07004
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from bloom.models.gan import SPEC_SIZE


# ---------------------------------------------------------------------------
# U-Net building blocks
# ---------------------------------------------------------------------------


class _EncoderBlock(nn.Module):
    """Single encoder (downsampling) block.

    Conv2d(stride=2) → [BatchNorm] → LeakyReLU(0.2).

    The first encoder block skips BatchNorm per the original paper.
    """

    def __init__(self, in_ch: int, out_ch: int, norm: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=not norm),
        ]
        if norm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)  # type: ignore[no-any-return]


class _DecoderBlock(nn.Module):
    """Single decoder (upsampling) block.

    ConvTranspose2d(stride=2) → BatchNorm → [Dropout(0.5)] → ReLU.

    Dropout applied on the first 3 decoder blocks per the original paper.
    """

    def __init__(self, in_ch: int, out_ch: int, dropout: bool = False) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        if dropout:
            layers.append(nn.Dropout(0.5))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# U-Net Generator
# ---------------------------------------------------------------------------


class UNetGenerator(nn.Module):
    """U-Net generator for spectrogram domain translation.

    Takes a source spectrogram and outputs a translated spectrogram of the
    same shape, preserving temporal-frequency structure via skip connections.

    Architecture (7 encoder + 7 decoder levels for 128×128 input):

        Encoder:
            E1: (1,  128, 128) → (64,  64, 64)  — no BN
            E2: (64,  64,  64) → (128, 32, 32)
            E3: (128, 32,  32) → (256, 16, 16)
            E4: (256, 16,  16) → (512, 8,  8)
            E5: (512, 8,   8)  → (512, 4,  4)
            E6: (512, 4,   4)  → (512, 2,  2)
            E7: (512, 2,   2)  → (512, 1,  1)   — bottleneck, no BN

        Decoder (concat with skip from matching encoder level):
            D1: 512          → (512, 2,   2)   — dropout
            D2: 512+512=1024 → (512, 4,   4)   — dropout
            D3: 512+512=1024 → (512, 8,   8)   — dropout
            D4: 512+512=1024 → (256, 16,  16)
            D5: 256+256=512  → (128, 32,  32)
            D6: 128+128=256  → (64,  64,  64)
            D7: 64+64=128    → (1,   128, 128)  — Tanh
    """

    def __init__(self) -> None:
        super().__init__()

        # Encoder blocks
        self.e1 = _EncoderBlock(1, 64, norm=False)    # 128 → 64
        self.e2 = _EncoderBlock(64, 128)               # 64  → 32
        self.e3 = _EncoderBlock(128, 256)              # 32  → 16
        self.e4 = _EncoderBlock(256, 512)              # 16  → 8
        self.e5 = _EncoderBlock(512, 512)              # 8   → 4
        self.e6 = _EncoderBlock(512, 512)              # 4   → 2
        self.e7 = _EncoderBlock(512, 512, norm=False)  # 2   → 1  (bottleneck)

        # Decoder blocks (input channels include the skip-connection concat)
        self.d1 = _DecoderBlock(512, 512, dropout=True)   # 1   → 2
        self.d2 = _DecoderBlock(1024, 512, dropout=True)  # 2   → 4   (512+512 skip)
        self.d3 = _DecoderBlock(1024, 512, dropout=True)  # 4   → 8   (512+512 skip)
        self.d4 = _DecoderBlock(1024, 256)                # 8   → 16  (512+512 skip)
        self.d5 = _DecoderBlock(512, 128)                 # 16  → 32  (256+256 skip)
        self.d6 = _DecoderBlock(256, 64)                  # 32  → 64  (128+128 skip)

        # Final upsampling layer — no BN, Tanh output
        self.d7 = nn.Sequential(
            nn.ConvTranspose2d(128, 1, kernel_size=4, stride=2, padding=1, bias=True),
            nn.Tanh(),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: Tensor) -> Tensor:
        """Translate source spectrogram to target domain.

        Args:
            x: Source spectrogram, shape (batch, 1, SPEC_SIZE, SPEC_SIZE).
               Values in [-1, 1].

        Returns:
            Translated spectrogram, shape (batch, 1, SPEC_SIZE, SPEC_SIZE).
            Values in [-1, 1].
        """
        # Encode — save each level for skip connections
        e1 = self.e1(x)   # (B, 64,  64, 64)
        e2 = self.e2(e1)  # (B, 128, 32, 32)
        e3 = self.e3(e2)  # (B, 256, 16, 16)
        e4 = self.e4(e3)  # (B, 512, 8,  8)
        e5 = self.e5(e4)  # (B, 512, 4,  4)
        e6 = self.e6(e5)  # (B, 512, 2,  2)
        e7 = self.e7(e6)  # (B, 512, 1,  1)  bottleneck

        # Decode — concatenate skip from matching encoder level
        d1 = self.d1(e7)                       # (B, 512, 2,  2)
        d2 = self.d2(torch.cat([d1, e6], 1))   # (B, 512, 4,  4)
        d3 = self.d3(torch.cat([d2, e5], 1))   # (B, 512, 8,  8)
        d4 = self.d4(torch.cat([d3, e4], 1))   # (B, 256, 16, 16)
        d5 = self.d5(torch.cat([d4, e3], 1))   # (B, 128, 32, 32)
        d6 = self.d6(torch.cat([d5, e2], 1))   # (B, 64,  64, 64)
        out = self.d7(torch.cat([d6, e1], 1))  # (B, 1,   128, 128)

        return out  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# PatchGAN Discriminator
# ---------------------------------------------------------------------------


class PatchGANDiscriminator(nn.Module):
    """PatchGAN discriminator for pix2pix (conditioned on source).

    Takes concatenated (source, target) spectrograms as a 2-channel input
    and outputs a grid of real/fake patch logits.

    For 128×128 input, produces 14×14 patch predictions — each patch covers
    a ~32×32 receptive field in the input (smaller than the classic 70×70
    PatchGAN for 256×256, appropriate for 128×128).

    Architecture:
        C2d(2→64,   k=4, s=2, p=1) → (64,  64, 64)  — no BN
        C2d(64→128, k=4, s=2, p=1) → (128, 32, 32)
        C2d(128→256,k=4, s=2, p=1) → (256, 16, 16)
        C2d(256→512,k=4, s=1, p=1) → (512, 15, 15)
        C2d(512→1,  k=4, s=1, p=1) → (1,   14, 14)  patch logits (no sigmoid)
    """

    def __init__(self) -> None:
        super().__init__()

        # Input: (batch, 2, 128, 128) — source + target channels concatenated
        self.conv = nn.Sequential(
            # (2,   128, 128) → (64,  64, 64)  — no BN on first layer
            nn.Conv2d(2, 64, kernel_size=4, stride=2, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            # (64,  64,  64) → (128, 32, 32)
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # (128, 32,  32) → (256, 16, 16)
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # (256, 16,  16) → (512, 15, 15)  — stride 1
            nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            # (512, 15,  15) → (1,   14, 14)  — stride 1, raw patch logits
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1, bias=True),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, source: Tensor, target: Tensor) -> Tensor:
        """Classify patches of a (source, target) spectrogram pair.

        Args:
            source: Source spectrogram, shape (batch, 1, SPEC_SIZE, SPEC_SIZE).
            target: Target spectrogram, shape (batch, 1, SPEC_SIZE, SPEC_SIZE).

        Returns:
            Patch logits, shape (batch, 1, 14, 14). No sigmoid — use
            BCEWithLogitsLoss in the training loop.
        """
        paired = torch.cat([source, target], dim=1)  # (batch, 2, 128, 128)
        return self.conv(paired)  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Convenience: patch discriminator spatial output size
# ---------------------------------------------------------------------------

PATCH_SIZE: int = 14  # Discriminator output spatial size for 128×128 input.

"""CycleGAN for unpaired chip-type spectrogram translation (SID ↔ MOD).

Two generators (G_AB: SID→MOD, G_BA: MOD→SID) and two PatchGAN discriminators
(D_A: judges SID, D_B: judges MOD).  Cycle consistency enforces that
G_BA(G_AB(x)) ≈ x and G_AB(G_BA(y)) ≈ y.

Generator architecture: ResNet with 9 residual blocks (for 128×128 input).
Discriminator architecture: 70×70 PatchGAN — outputs an NxN grid of real/fake
scores rather than a single scalar.

References:
    Zhu et al., "Unpaired Image-to-Image Translation using Cycle-Consistent
    Adversarial Networks" (2017). https://arxiv.org/abs/1708.00538
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

SPEC_SIZE: int = 128  # Both height (N_MELS=128) and width (time frames).


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def _conv_block(
    in_channels: int,
    out_channels: int,
    *,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    use_bias: bool = False,
    activation: nn.Module | None = None,
) -> nn.Sequential:
    """Conv2d + InstanceNorm2d + optional activation."""
    layers: list[nn.Module] = [
        nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride, padding=padding, bias=use_bias,
        ),
        nn.InstanceNorm2d(out_channels, affine=False, track_running_stats=False),
    ]
    if activation is not None:
        layers.append(activation)
    return nn.Sequential(*layers)


class ResidualBlock(nn.Module):
    """Single ResNet residual block used inside the generator.

    Two conv layers with InstanceNorm and ReLU, plus a skip connection.
    Reflection padding avoids border artefacts common with zero-padding.

    Args:
        channels: Number of input (and output) feature channels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            nn.InstanceNorm2d(channels, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            nn.InstanceNorm2d(channels, affine=False, track_running_stats=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Generator — ResNet with 9 residual blocks
# ---------------------------------------------------------------------------


class Generator(nn.Module):
    """ResNet-based generator for spectrogram domain translation.

    Takes a spectrogram (batch, 1, 128, 128) in domain A and outputs a
    spectrogram (batch, 1, 128, 128) in domain B.

    Architecture:
        1 × ReflectionPad + Conv (7×7) →  initial feature extraction (64 ch)
        2 × downsampling Conv (stride 2) → (128 ch → 256 ch)
        9 × ResidualBlock (256 ch)
        2 × upsampling ConvTranspose (stride 2) → (128 ch → 64 ch)
        1 × ReflectionPad + Conv (7×7) + Tanh → output

    Args:
        n_residual: Number of residual blocks (9 for 128×128 input).
    """

    def __init__(self, n_residual: int = 9) -> None:
        super().__init__()

        # --- Initial feature extraction ---
        init_block: list[nn.Module] = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(1, 64, kernel_size=7, bias=False),
            nn.InstanceNorm2d(64, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
        ]

        # --- Downsampling (×2 each layer) ---
        down_block: list[nn.Module] = [
            # 64 → 128, /2
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(128, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
            # 128 → 256, /2
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(256, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
        ]

        # --- Residual blocks ---
        res_blocks: list[nn.Module] = [ResidualBlock(256) for _ in range(n_residual)]

        # --- Upsampling (×2 each layer) ---
        up_block: list[nn.Module] = [
            # 256 → 128, ×2
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1,
                               output_padding=1, bias=False),
            nn.InstanceNorm2d(128, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
            # 128 → 64, ×2
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1,
                               output_padding=1, bias=False),
            nn.InstanceNorm2d(64, affine=False, track_running_stats=False),
            nn.ReLU(inplace=True),
        ]

        # --- Output projection ---
        out_block: list[nn.Module] = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, 1, kernel_size=7, bias=False),
            nn.Tanh(),
        ]

        self.net = nn.Sequential(
            *init_block,
            *down_block,
            *res_blocks,
            *up_block,
            *out_block,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.InstanceNorm2d) and m.weight is not None:
                nn.init.constant_(m.weight, 1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x: Tensor) -> Tensor:
        """Translate spectrogram from one chip domain to another.

        Args:
            x: Input spectrogram, shape (batch, 1, 128, 128). Values in [-1, 1].

        Returns:
            Translated spectrogram, shape (batch, 1, 128, 128). Values in [-1, 1].
        """
        return self.net(x)  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Discriminator — 70×70 PatchGAN
# ---------------------------------------------------------------------------


class PatchDiscriminator(nn.Module):
    """70×70 PatchGAN discriminator.

    Takes a spectrogram (batch, 1, 128, 128) and outputs an NxN grid of
    real/fake scores (batch, 1, N, N).  Each score covers a 70×70 receptive
    field in the input.  MSE (LSGAN) loss works well on these patch scores.

    Architecture (n_layers=3):
        Conv(1→64, k4s2) + LeakyReLU
        Conv(64→128, k4s2) + IN + LeakyReLU
        Conv(128→256, k4s2) + IN + LeakyReLU
        Conv(256→512, k4s1) + IN + LeakyReLU
        Conv(512→1, k4s1)   (patch output — no activation)

    Args:
        n_layers: Number of intermediate conv layers (default 3 → 70×70 PF).
    """

    def __init__(self, n_layers: int = 3) -> None:
        super().__init__()

        layers: list[nn.Module] = [
            # First layer — no InstanceNorm.
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        nf = 64
        for i in range(1, n_layers + 1):
            nf_prev = nf
            nf = min(nf * 2, 512)
            stride = 1 if i == n_layers else 2
            layers += [
                nn.Conv2d(nf_prev, nf, kernel_size=4, stride=stride, padding=1, bias=False),
                nn.InstanceNorm2d(nf, affine=False, track_running_stats=False),
                nn.LeakyReLU(0.2, inplace=True),
            ]

        # Final projection to 1 channel — no activation (LSGAN / BCE both work).
        layers.append(
            nn.Conv2d(nf, 1, kernel_size=4, stride=1, padding=1, bias=True)
        )

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x: Tensor) -> Tensor:
        """Score a spectrogram patch-by-patch.

        Args:
            x: Spectrogram, shape (batch, 1, 128, 128).

        Returns:
            Patch score grid, shape (batch, 1, N, N).  Higher = more real.
            No activation — raw logits for LSGAN or BCE with logits.
        """
        return self.net(x)  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Loss helpers
# ---------------------------------------------------------------------------


def adversarial_loss(pred: Tensor, target_is_real: bool) -> Tensor:
    """LSGAN adversarial loss (MSE against 1 for real, 0 for fake).

    Args:
        pred: Discriminator output, any shape.
        target_is_real: True → target label 1 (real), False → 0 (fake).

    Returns:
        Scalar MSE loss.
    """
    target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
    return nn.functional.mse_loss(pred, target)


def cycle_consistency_loss(reconstructed: Tensor, original: Tensor) -> Tensor:
    """L1 cycle consistency loss.

    Args:
        reconstructed: G_BA(G_AB(x)) or G_AB(G_BA(y)).
        original: x or y.

    Returns:
        Scalar L1 loss.
    """
    return nn.functional.l1_loss(reconstructed, original)


def identity_loss(identity_out: Tensor, target: Tensor) -> Tensor:
    """L1 identity loss — penalises unnecessary modification of same-domain input.

    Args:
        identity_out: G_AB(y) or G_BA(x) (generator applied to its own target domain).
        target: y or x (the original).

    Returns:
        Scalar L1 loss.
    """
    return nn.functional.l1_loss(identity_out, target)

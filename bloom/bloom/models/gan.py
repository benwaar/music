"""Vanilla GAN for mel-spectrogram generation.

Generator: latent noise → spectrogram (1, N_MELS, N_MELS) using ConvTranspose2d.
Discriminator: spectrogram → real/fake scalar using Conv2d + spectral norm.

Output shape matches the dataset: (batch, 1, 128, 128).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.utils import spectral_norm

# Fixed spatial size — dataset spectrograms are centre-cropped / padded to this.
SPEC_SIZE: int = 128  # Both height (N_MELS=128) and width (time frames).


class Generator(nn.Module):
    """Noise → spectrogram.

    Takes a latent vector of shape (batch, latent_dim) and produces a
    spectrogram of shape (batch, 1, SPEC_SIZE, SPEC_SIZE).

    Architecture:
        FC → reshape to (512, 4, 4) →
        ConvTranspose2d ×5 (each doubles spatial dims) → (1, 128, 128).
    """

    def __init__(self, latent_dim: int = 100) -> None:
        super().__init__()
        self.latent_dim = latent_dim

        # Project and reshape.
        self.fc = nn.Linear(latent_dim, 512 * 4 * 4)

        self.deconv = nn.Sequential(
            # (512, 4, 4) → (256, 8, 8)
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # (256, 8, 8) → (128, 16, 16)
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # (128, 16, 16) → (64, 32, 32)
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # (64, 32, 32) → (32, 64, 64)
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # (32, 64, 64) → (1, 128, 128)
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.ConvTranspose2d, nn.Linear)):
                nn.init.normal_(m.weight, 0.0, 0.02)
            if isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            z: Latent vector, shape (batch, latent_dim).

        Returns:
            Spectrogram, shape (batch, 1, SPEC_SIZE, SPEC_SIZE). Values in [-1, 1].
        """
        x = self.fc(z)                        # (batch, 512*4*4)
        x = x.view(x.size(0), 512, 4, 4)      # (batch, 512, 4, 4)
        return self.deconv(x)  # type: ignore[no-any-return]


class Discriminator(nn.Module):
    """Spectrogram → real/fake probability.

    Takes a spectrogram of shape (batch, 1, SPEC_SIZE, SPEC_SIZE) and
    returns a scalar probability per sample.

    Architecture:
        Conv2d ×5 (each halves spatial dims) + spectral norm → FC → sigmoid.
    """

    def __init__(self) -> None:
        super().__init__()

        self.conv = nn.Sequential(
            # (1, 128, 128) → (64, 64, 64)
            spectral_norm(nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            # (64, 64, 64) → (128, 32, 32)
            spectral_norm(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            # (128, 32, 32) → (256, 16, 16)
            spectral_norm(nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            # (256, 16, 16) → (512, 8, 8)
            spectral_norm(nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            # (512, 8, 8) → (1, 4, 4)
            spectral_norm(nn.Conv2d(512, 1, kernel_size=4, stride=2, padding=1, bias=False)),
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * 4, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Spectrogram, shape (batch, 1, SPEC_SIZE, SPEC_SIZE).

        Returns:
            Probability tensor, shape (batch, 1).
        """
        features = self.conv(x)   # (batch, 1, 4, 4)
        return self.fc(features)  # type: ignore[no-any-return]

"""WGAN-GP: Wasserstein GAN with Gradient Penalty for mel-spectrogram generation.

Critic replaces the Discriminator — no sigmoid, raw unbounded scores.
Gradient penalty enforces the 1-Lipschitz constraint instead of weight clipping.

References:
    Gulrajani et al., "Improved Training of Wasserstein GANs" (2017).
    https://arxiv.org/abs/1704.00028
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torch.autograd import grad

from bloom.models.gan import SPEC_SIZE

# Re-export Generator so callers only need to import from wgan when desired.
from bloom.models.gan import Generator as Generator  # noqa: F401


class Critic(nn.Module):
    """Spectrogram → unbounded real-valued score (no sigmoid).

    Takes a spectrogram of shape (batch, 1, SPEC_SIZE, SPEC_SIZE) and
    returns a raw scalar score per sample.  Higher = more real.

    Architecture mirrors Discriminator but drops sigmoid and spectral norm
    (WGAN-GP uses gradient penalty instead of spectral norm for stability).
    Uses Layer Norm instead of Batch Norm — recommended for WGAN critics
    because batch statistics can interfere with the gradient penalty.
    """

    def __init__(self) -> None:
        super().__init__()

        self.conv = nn.Sequential(
            # (1, 128, 128) → (64, 64, 64)
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            # (64, 64, 64) → (128, 32, 32)
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=True),
            nn.GroupNorm(num_groups=8, num_channels=128),
            nn.LeakyReLU(0.2, inplace=True),
            # (128, 32, 32) → (256, 16, 16)
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=True),
            nn.GroupNorm(num_groups=8, num_channels=256),
            nn.LeakyReLU(0.2, inplace=True),
            # (256, 16, 16) → (512, 8, 8)
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1, bias=True),
            nn.GroupNorm(num_groups=8, num_channels=512),
            nn.LeakyReLU(0.2, inplace=True),
            # (512, 8, 8) → (1, 4, 4)
            nn.Conv2d(512, 1, kernel_size=4, stride=2, padding=1, bias=True),
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * 4, 1),
            # No sigmoid — raw score for Wasserstein loss.
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass.

        Args:
            x: Spectrogram, shape (batch, 1, SPEC_SIZE, SPEC_SIZE).

        Returns:
            Score tensor, shape (batch, 1).  Unbounded — no activation.
        """
        features = self.conv(x)   # (batch, 1, 4, 4)
        return self.fc(features)  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Gradient penalty
# ---------------------------------------------------------------------------

def compute_gradient_penalty(
    critic: Critic,
    real: Tensor,
    fake: Tensor,
    device: torch.device,
) -> Tensor:
    """Compute WGAN-GP gradient penalty.

    Interpolates uniformly between real and fake samples, computes the
    critic score on the interpolated batch, then penalises the gradient
    norm for deviating from 1 (enforces 1-Lipschitz constraint).

    Args:
        critic: The Critic network.
        real: Real spectrograms, shape (batch, 1, H, W).
        fake: Fake spectrograms, shape (batch, 1, H, W).
        device: Computation device.

    Returns:
        Scalar gradient penalty (mean over batch).
    """
    batch_size = real.size(0)

    # Random interpolation coefficient per sample.
    alpha = torch.rand(batch_size, 1, 1, 1, device=device)
    alpha = alpha.expand_as(real)

    interpolated = (alpha * real + (1.0 - alpha) * fake.detach()).requires_grad_(True)

    critic_interp = critic(interpolated)  # (batch, 1)

    # Gradient of critic output w.r.t. interpolated inputs.
    gradients = grad(
        outputs=critic_interp,
        inputs=[interpolated],
        grad_outputs=torch.ones_like(critic_interp, device=device),
        create_graph=True,
        retain_graph=True,
    )[0]  # (batch, 1, H, W)

    # Flatten to (batch, C*H*W) then compute L2 norm per sample.
    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)  # (batch,)

    # Penalty: (||grad|| - 1)^2, averaged over batch.
    penalty: Tensor = ((gradient_norm - 1.0) ** 2).mean()
    return penalty


# ---------------------------------------------------------------------------
# Wasserstein loss helpers
# ---------------------------------------------------------------------------

def critic_loss(
    critic_real: Tensor,
    critic_fake: Tensor,
    gradient_penalty: Tensor,
    lambda_gp: float = 10.0,
) -> Tensor:
    """WGAN-GP critic loss.

    Critic maximises E[C(real)] - E[C(fake)], so we minimise the negation.

    Args:
        critic_real: Critic scores on real samples, shape (batch, 1).
        critic_fake: Critic scores on fake samples, shape (batch, 1).
        gradient_penalty: Precomputed gradient penalty scalar.
        lambda_gp: Gradient penalty weight (default 10 from paper).

    Returns:
        Scalar loss.
    """
    return -critic_real.mean() + critic_fake.mean() + lambda_gp * gradient_penalty


def generator_loss(critic_fake: Tensor) -> Tensor:
    """WGAN-GP generator loss.

    Generator minimises -E[C(fake)] (wants critic to score fakes highly).

    Args:
        critic_fake: Critic scores on generated samples, shape (batch, 1).

    Returns:
        Scalar loss.
    """
    return -critic_fake.mean()

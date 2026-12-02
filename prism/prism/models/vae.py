"""Melody VAE: encoder, decoder, and full VAE with reparameterisation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import cast

from prism.schemas.config import TrainingConfig


class MelodyEncoder(nn.Module):
    """GRU encoder: note sequence → (mu, log_var) in latent space."""

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_log_var = nn.Linear(hidden_dim, latent_dim)

    def reparameterise(self, mu: Tensor, log_var: Tensor) -> Tensor:
        """Sample z via the reparameterisation trick: z = mu + eps * std."""
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """x: (batch, seq_len, input_dim) → (mu, log_var) each (batch, latent_dim)."""
        _, h = self.gru(x)   # h: (1, batch, hidden_dim)
        h = h.squeeze(0)     # (batch, hidden_dim)
        return self.fc_mu(h), self.fc_log_var(h)


class MelodyDecoder(nn.Module):
    """GRU decoder: latent z → reconstructed note sequence."""

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int,
        output_dim: int,
        seq_len: int,
    ) -> None:
        super().__init__()
        self._seq_len = seq_len
        self._output_dim = output_dim
        self.fc_hidden = nn.Linear(latent_dim, hidden_dim)
        self.gru = nn.GRU(output_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, z: Tensor) -> Tensor:
        """z: (batch, latent_dim) → (batch, seq_len, output_dim)."""
        h = self.fc_hidden(z).unsqueeze(0)  # (1, batch, hidden_dim)
        batch = z.shape[0]
        inp = torch.zeros(batch, self._seq_len, self._output_dim, device=z.device)
        out, _ = self.gru(inp, h)           # (batch, seq_len, hidden_dim)
        result: Tensor = self.fc_out(out)
        return result


class MelodyVAE(nn.Module):
    """Full VAE wrapping encoder + decoder. Loss uses config.kl_weight."""

    def __init__(self, input_dim: int, seq_len: int, config: TrainingConfig) -> None:
        super().__init__()
        self._config = config
        self.encoder = MelodyEncoder(input_dim, config.hidden_dim, config.latent_dim)
        self.decoder = MelodyDecoder(config.latent_dim, config.hidden_dim, input_dim, seq_len)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """x: (batch, seq_len, input_dim) → (reconstructed, mu, log_var)."""
        mu, log_var = self.encoder(x)
        z = self.encoder.reparameterise(mu, log_var)
        reconstructed = self.decoder(z)
        return reconstructed, mu, log_var

    def loss_components(
        self,
        original: Tensor,
        reconstructed: Tensor,
        mu: Tensor,
        log_var: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute (total_loss, recon_loss, kl_loss) tensors."""
        recon = F.mse_loss(reconstructed, original, reduction="mean")
        kl = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
        total = recon + self._config.kl_weight * kl
        return total, recon, kl

    def loss(
        self,
        original: Tensor,
        reconstructed: Tensor,
        mu: Tensor,
        log_var: Tensor,
    ) -> Tensor:
        """Total scalar loss for backprop (reconstruction + weighted KL)."""
        total, _, _ = self.loss_components(original, reconstructed, mu, log_var)
        return total

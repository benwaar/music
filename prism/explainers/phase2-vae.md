# Phase 2 — Variational Autoencoder (VAE)

## What it is

A Variational Autoencoder is a neural network that learns to compress data into a compact **latent space** and reconstruct it back. Unlike a plain autoencoder (which maps to a fixed point), a VAE maps each input to a **probability distribution** — specifically a Gaussian described by a mean `mu` and a log-variance `log_var`. Sampling from that distribution gives you the latent vector `z`.

This distributional encoding is the key difference: because every training example occupies a region of latent space rather than a single point, the space between examples is smooth and meaningful. You can interpolate between two melodies in latent space and get something musically coherent — not random noise.

---

## How it works in this project

The Prism VAE (`prism/models/vae.py`) has three parts.

**Encoder** — a GRU reads the note sequence and produces `(mu, log_var)`:

```python
class MelodyEncoder(nn.Module):
    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        _, h = self.gru(x)   # h: (1, batch, hidden_dim)
        h = h.squeeze(0)
        return self.fc_mu(h), self.fc_log_var(h)
```

**Reparameterisation trick** — to sample `z` while keeping gradients flowing:

```python
def reparameterise(self, mu: Tensor, log_var: Tensor) -> Tensor:
    std = torch.exp(0.5 * log_var)
    eps = torch.randn_like(std)
    return mu + eps * std
```

The random noise `eps` is separated from the learnable parameters, so backprop can still reach `mu` and `log_var`. Without this trick, sampling would break the gradient path.

**ELBO loss** — two terms, computed in `loss_components`:

```python
recon = F.mse_loss(reconstructed, original, reduction="mean")
kl = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
total = recon + config.kl_weight * kl
```

- **Reconstruction loss** (MSE): how accurately the decoder rebuilds the input.
- **KL divergence**: how far the encoded distribution is from a standard normal `N(0, 1)`. This regularises the latent space — it stops the model from just memorising inputs by forcing encodings to stay near the origin.

`kl_weight` controls the trade-off. High values → structured latent space but blurry reconstructions. Low values → sharp reconstructions but a collapsed space with no interpolation structure.

---

## Comparison to alternatives

| Model | Latent space | Reconstruction | Generative? |
|-------|-------------|----------------|-------------|
| Autoencoder | Fixed points | Sharp | Poor — gaps between points are noise |
| **VAE** | Distributions | Softer | Good — space is smooth and continuous |
| GAN | None | Sharp | Good — but no encoder, can't encode inputs |

The VAE is the right choice here because we want both: **encode** existing melodies to study them, and **interpolate** between them to explore the space.

---

## Key takeaways

- A VAE encodes inputs to distributions, not points — this is what makes interpolation meaningful.
- The reparameterisation trick (`z = mu + eps * std`) lets gradients flow through sampling.
- KL divergence regularises the latent space by pulling distributions toward `N(0, 1)`.
- `kl_weight` is a tuning knob: higher = more regular space, lower = better reconstruction.
- ELBO (Evidence Lower BOund) = reconstruction loss + KL loss; maximising it is the training objective.

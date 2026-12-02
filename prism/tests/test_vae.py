import torch
import torch.optim as optim

from prism.models.vae import MelodyEncoder, MelodyDecoder, MelodyVAE
from prism.schemas.config import TrainingConfig

BATCH = 4
SEQ_LEN = 32
INPUT_DIM = 2
CONFIG = TrainingConfig(latent_dim=16, hidden_dim=64, kl_weight=1.0)


def _make_vae() -> MelodyVAE:
    return MelodyVAE(input_dim=INPUT_DIM, seq_len=SEQ_LEN, config=CONFIG)


def _make_input() -> torch.Tensor:
    return torch.randn(BATCH, SEQ_LEN, INPUT_DIM)


# --- Shape tests ---

def test_encoder_output_shapes() -> None:
    enc = MelodyEncoder(INPUT_DIM, CONFIG.hidden_dim, CONFIG.latent_dim)
    x = _make_input()
    mu, log_var = enc(x)
    assert mu.shape == (BATCH, CONFIG.latent_dim)
    assert log_var.shape == (BATCH, CONFIG.latent_dim)


def test_decoder_output_shape() -> None:
    dec = MelodyDecoder(CONFIG.latent_dim, CONFIG.hidden_dim, INPUT_DIM, SEQ_LEN)
    z = torch.randn(BATCH, CONFIG.latent_dim)
    out = dec(z)
    assert out.shape == (BATCH, SEQ_LEN, INPUT_DIM)


def test_vae_forward_shapes() -> None:
    model = _make_vae()
    x = _make_input()
    reconstructed, mu, log_var = model(x)
    assert reconstructed.shape == x.shape
    assert mu.shape == (BATCH, CONFIG.latent_dim)
    assert log_var.shape == (BATCH, CONFIG.latent_dim)


# --- Loss tests ---

def test_loss_is_positive() -> None:
    model = _make_vae()
    x = _make_input()
    reconstructed, mu, log_var = model(x)
    loss = model.loss(x, reconstructed, mu, log_var)
    assert loss.item() > 0.0


# --- Reparameterisation tests ---

def test_reparameterise_produces_different_samples() -> None:
    enc = MelodyEncoder(INPUT_DIM, CONFIG.hidden_dim, CONFIG.latent_dim)
    x = _make_input()
    mu, log_var = enc(x)
    z1 = enc.reparameterise(mu, log_var)
    z2 = enc.reparameterise(mu, log_var)
    assert not torch.allclose(z1, z2), "Two independent samples should differ"


# --- Round-trip training test ---

def test_round_trip_loss_decreases() -> None:
    """Loss should strictly decrease over several gradient steps on fixed data."""
    torch.manual_seed(0)
    model = _make_vae()
    x = _make_input()
    optimiser = optim.Adam(model.parameters(), lr=1e-2)

    losses: list[float] = []
    for _ in range(15):
        optimiser.zero_grad()
        reconstructed, mu, log_var = model(x)
        loss = model.loss(x, reconstructed, mu, log_var)
        loss.backward()
        optimiser.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0], (
        f"Loss did not decrease: {losses[0]:.4f} → {losses[-1]:.4f}"
    )

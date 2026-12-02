# Replay Buffer (GAN Training Stability)

## What it is

A replay buffer stores recently generated fake images and feeds a **mix of old and current fakes** to the discriminator, instead of only the latest batch.

Without it: the discriminator is trained only on the fakes the generator just produced. After a few steps, the discriminator becomes very good at spotting the current generator's specific artefacts — but forgets what earlier failures looked like. This can cause oscillation: the generator evolves, the discriminator forgets, the generator regresses.

With a replay buffer: the discriminator sees a mix of recent and older fakes. It stays calibrated across the generator's training trajectory, not just its current state. Training is smoother.

## How it works in this project

`ReplayBuffer` in `bloom/models/train_cyclegan.py`:

```python
class ReplayBuffer:
    def __init__(self, max_size: int = 50) -> None:
        self.data: list[Tensor] = []

    def push_and_pop(self, images: Tensor) -> Tensor:
        # For each image in the batch:
        # - If buffer has space: store it, return current
        # - Else with 50% chance: swap with a random stored image
        # - Else: return current without storing
```

The 50/50 split is deliberate. If you always returned stored images, the discriminator would chase a stale distribution. If you never stored, there's no replay. 50% balances freshness and historical coverage.

It's used in the discriminator training step:

```python
# Train D_A
fake_a_buf = buf_a.push_and_pop(fake_a.detach())   # mixed batch
fake_pred_a = d_a(fake_a_buf)                        # discriminator sees mix
```

`.detach()` stops gradients flowing back through the buffer into the generator — the buffer is discriminator-only.

There are two buffers: `buf_a` for SID fakes (from G_BA), `buf_b` for MOD fakes (from G_AB).

## Comparisons

| Approach | What discriminator trains on |
|---|---|
| No buffer | Only current-step fakes |
| Replay buffer (this) | 50% old fakes, 50% current |
| Full experience replay | Uniform sample from entire history |

The 50-image buffer (default) is from the original CycleGAN paper — large enough to cover several training cycles, small enough that samples don't get too stale. Pix2pix does not use a replay buffer (the conditional pairing already stabilises training).

## Key takeaways

- Replay buffers are a training trick, not part of the model architecture. They affect stability, not what the model learns at convergence.
- Max size 50 is standard from the CycleGAN paper — a practical value, not derived theoretically.
- The 50% swap probability balances freshness vs. historical coverage.
- Always `detach()` images before the buffer — you're training the discriminator, not the generator.
- CycleGAN uses it; pix2pix generally doesn't need it because direct L1 supervision already stabilises training.

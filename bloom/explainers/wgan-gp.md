# Wasserstein GAN with Gradient Penalty (WGAN-GP)

## What it is

WGAN-GP fixes the two biggest problems with vanilla GAN training: unstable training and a loss function that doesn't tell you if the generator is improving.

**The root problem**: vanilla GAN uses Jensen-Shannon (JS) divergence to measure how different the real and fake distributions are. When the distributions don't overlap (common early in training), JS divergence is flat — the gradient is zero and the generator learns nothing. This causes training to stall or oscillate.

**Wasserstein distance** (also called Earth Mover's distance) measures how much "work" it takes to transform one distribution into the other. Crucially, it is defined and smooth even when distributions have no overlap — the generator always gets a gradient signal.

The key theoretical requirement is that the function estimating Wasserstein distance must be **1-Lipschitz**: its gradients can't have norm greater than 1 anywhere. The original WGAN enforced this by clipping weights — crude and limiting. **WGAN-GP** (Gulrajani et al., 2017) replaces clipping with a **gradient penalty** term in the loss.

## How it works in this project

`bloom/models/wgan.py` makes three changes from vanilla GAN:

**1. Critic replaces Discriminator** (`Critic` class):
- No `Sigmoid` at the end — outputs an **unbounded real-valued score**, not a probability
- Higher score = more real. The critic scores real samples up and fake samples down.
- Uses `GroupNorm` instead of `BatchNorm` — batch statistics can interfere with the gradient penalty computation; group/layer norm is safer.

**2. Gradient penalty** (`compute_gradient_penalty`):
- Samples random interpolated points between real and fake spectrograms: `x̂ = α·real + (1-α)·fake` where `α ~ Uniform(0,1)`
- Computes the critic's gradient at each `x̂` using `torch.autograd.grad`
- Penalises deviations from gradient norm = 1: `penalty = E[(||∇C(x̂)||₂ - 1)²]`

**3. Wasserstein losses**:
```
critic_loss  = -E[C(real)] + E[C(fake)] + λ·penalty    # λ=10 from paper
generator_loss = -E[C(fake)]                             # G wants C(fake) → ∞
```

**Training loop** (`bloom/models/train_wgan.py`):
- Train critic **5 steps per generator step** (n_critic=5) — standard WGAN practice, the critic needs to converge before the generator gets a signal
- Each critic step computes a fresh gradient penalty

## Comparisons

**Why not weight clipping (original WGAN)?** Clipping constrains the critic to be constant near its limits — it can only use a small part of its capacity. The gradient penalty is a soft constraint that lets the critic use its full capacity everywhere except where penalty fires.

**Why λ=10?** Empirical from the paper. Too small and the Lipschitz constraint is not enforced. Too large and the critic focuses entirely on the penalty rather than learning the distribution.

**Why n_critic=5?** The critic must closely approximate Wasserstein distance before the generator gradient is meaningful. Training G every step (like vanilla GAN) doesn't give the critic time to converge.

| Feature | Vanilla GAN | WGAN (clip) | **WGAN-GP** |
|---|---|---|---|
| Loss type | BCE / JS div | Wasserstein | Wasserstein |
| Lipschitz enforcement | Spectral norm | Weight clipping | Gradient penalty |
| Gradient signal when no overlap | None | Exists | Exists |
| Training stability | Brittle | Moderate | Good |
| Loss tracks quality | No | Yes | Yes |

## Key takeaways

- The critic's loss value is a meaningful metric — a decreasing Wasserstein distance means the generator is actually improving. Vanilla GAN loss doesn't have this property.
- No `Sigmoid` on the critic. This is a common mistake. A sigmoid would destroy the unbounded scores that Wasserstein distance requires.
- `GroupNorm` over `BatchNorm` in the critic — batch norm uses batch statistics that can corrupt the per-sample gradients needed for the penalty.
- `lambda_gp=10` and `n_critic=5` are from the original paper. They are good defaults; adjust if training is unstable.
- The gradient penalty is computed on interpolated samples (not real or fake alone) — this enforces the Lipschitz constraint in the region between the two distributions, which is where the critic is used.

# Generative Adversarial Networks (GANs)

## What it is

A GAN trains two neural networks against each other:

- **Generator (G)**: Takes random noise as input and outputs a fake sample (here, a spectrogram). It has never seen a real sample directly — it learns only from the discriminator's feedback.
- **Discriminator (D)**: Takes a sample (real or fake) and outputs a probability that it is real. It is trained to tell real from fake.

Training alternates: D gets better at detecting fakes, which forces G to produce more convincing fakes, which forces D to improve further. When training converges, G produces samples that D cannot distinguish from real ones.

The loss function is **Binary Cross-Entropy (BCE)**:
- D maximises: `log D(real) + log(1 - D(fake))`
- G minimises: `log(1 - D(fake))` — equivalently maximises `log D(fake)`

## How it works in this project

`bloom/models/gan.py` defines both networks. The architecture is symmetric:

**Generator** (`bloom/models/gan.py:Generator`):
- Input: latent vector `z` of shape `(batch, 100)` (100-dimensional noise from N(0,1))
- FC layer projects to `(batch, 512*4*4)`, then reshape to `(batch, 512, 4, 4)`
- 5× `ConvTranspose2d` layers, each doubling spatial dims: 4→8→16→32→64→128
- Final activation: `Tanh` — outputs in [-1, 1] to match normalised spectrogram range

**Discriminator** (`bloom/models/gan.py:Discriminator`):
- Input: spectrogram `(batch, 1, 128, 128)`
- 5× `Conv2d` layers with `spectral_norm`, each halving spatial dims: 128→64→32→16→8→4
- FC + `Sigmoid` — outputs probability in [0, 1]
- `LeakyReLU(0.2)` activations (better than ReLU for discriminators — avoids dead neurons)

Weight initialisation uses `N(0, 0.02)` — a GAN training convention from DCGAN.

`bloom/models/train_gan.py` alternates:
1. Train D on a batch of real + a batch of fake spectrograms
2. Train G by fooling D on a fresh batch of fake spectrograms

## Comparisons

**Mode collapse** is the main failure mode of vanilla GANs. The generator finds a small set of samples that fool the discriminator and repeatedly outputs them. Symptoms: low training loss but all generated spectrograms look identical.

The spectral norm on D is a mitigation — it bounds the Lipschitz constant of D, stabilising gradients. But vanilla GAN training is still brittle. The loss does not correlate well with output quality: a low generator loss just means D is confused, not that G is producing good spectrograms.

Compare with WGAN-GP, which replaces BCE with Wasserstein distance — a more meaningful metric (see `explainers/wgan-gp.md`).

| Property | Vanilla GAN | WGAN-GP |
|---|---|---|
| Loss meaning | Low = D confused | Correlates with quality |
| Mode collapse risk | High | Lower |
| Training stability | Brittle | More stable |
| Complexity | Simple | More moving parts |

## Key takeaways

- GANs do not use a fixed target — the loss landscape shifts every step because D is also being trained. This makes them harder to train than standard supervised models.
- The latent dim of 100 is a convention. It represents the "degrees of freedom" of the generated output — the generator must learn to map a 100D Gaussian to the full distribution of spectrograms.
- Spectral norm on D bounds its gradients, preventing it from becoming too strong (which makes G's gradients vanish). It is a lighter alternative to gradient penalty.
- `Tanh` output is critical — it aligns the generator's output range [-1, 1] with the normalised spectrogram range [-1, 1].
- The 5-layer symmetric architecture (4→128 and 128→4) is DCGAN-style: simple, well-understood, a good baseline before moving to more complex architectures.

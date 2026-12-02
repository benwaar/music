---
marp: true
theme: default
paginate: true
style: |
  section {
    font-family: 'Segoe UI', system-ui, sans-serif;
  }
  section.title-slide {
    background: #1a1a2e;
    color: #fff;
  }
  section.title-slide h1 {
    font-size: 2.6em;
    margin-bottom: 0.1em;
    color: #fff !important;
  }
  section.title-slide p {
    color: rgba(255,255,255,0.7);
  }
  section.title-slide strong {
    color: #a855f7;
  }
  section.title-slide a {
    color: rgba(255,255,255,0.5);
    font-size: 0.6em;
    text-decoration: none;
  }
  section:not(.title-slide) h2 {
    color: #1a1a2e;
    border-bottom: 2px solid #a855f7;
    padding-bottom: 0.2em;
  }
  em {
    color: #555;
  }
  table {
    font-size: 0.85em;
  }
  table th {
    background: #1a1a2e;
    color: #fff;
  }
  code {
    background: #f3e8fe;
    font-size: 0.85em;
  }
---

<!-- _class: title-slide -->
<!-- _paginate: false -->

![bg left:30% contain](logo.svg)

# Prism

**Cross-modal learning — audio to visual through shared latent spaces**

A VAE that learns what melodies look like, inspired by chromesthesia.

---

## The vision

Multimodal AI translates between images, text, and audio through **latent spaces** — shared internal representations where meaning is encoded as geometry. That's how an LLM takes a sunset image and writes music for it. Powerful, but opaque.

Prism makes it visible. We built a small neural network that compresses melodies into a 32-dimensional space we can inspect, walk through, and sample from. Then we mapped it to colour.

**What we proved:**
- Similar melodies cluster together by feel, not by notes
- A cross-modal head maps melody encodings to visual parameters
- The same dimensions art historians found in Rothko's work emerged independently from the data

---

## The vision — what it looks like

![bg right:55% contain](../_data/plots/demo_rothko.png)

Each melody produces a unique Rothko-style colour field painting.

**Where it goes:**
- Personalised chromesthesia — calibrate to how *you* experience sound ↔ colour
- Reverse direction — feed in a painting, get a melody back
- The pattern transfers to any cross-modal domain

---

A study of representation learning — training a Variational Autoencoder (VAE) to compress melodies into a meaningful latent space, then mapping that space to visual parameters.

The name comes from a prism splitting light — here we split audio through a visual lens.

| Component | Detail |
|-----------|--------|
| **Architecture** | VAE encoder/decoder on melody sequences |
| **Latent space** | Learned compression — similar melodies cluster together |
| **Cross-modal head** | Maps latent vectors to colour, energy, motion |
| **Data** | Labelled melody JSONs with 7 semantic dimensions |
| **Inspiration** | Chromesthesia — hearing colour, seeing sound |

---

## Why a VAE?

A Variational Autoencoder learns to compress data into a smooth, continuous space. Unlike a plain autoencoder, the VAE's latent space is *structured* — you can walk between points and get meaningful interpolations.

- **Encode** — a melody goes in, a compact latent vector comes out
- **Decode** — a latent vector goes in, a melody comes out
- **Interpolate** — blend two melodies smoothly by moving between their vectors
- **Sample** — pick a random point in latent space, decode a new melody

This is the foundation for cross-modal mapping: if the latent space captures musical meaning (mood, energy, rhythm), a second network can learn to translate that meaning into visual parameters.

---

## The cross-modal bridge

The same melody triggers both sound and colour in chromesthesia. Prism builds that bridge computationally.

```
Melody → VAE encoder → latent vector → cross-modal head → visual params
  notes, rhythm           z ∈ ℝ^d         colour, energy,
  tempo, mood                              motion, texture
```

- **Shared representation** — one vector captures the essence of a melody
- **Multiple outputs** — the same vector drives audio reconstruction AND visual generation
- **Grounded in perception** — labels come from human descriptions (mood, imagery, character)

The key insight: if two melodies feel similar to a listener, their latent vectors should be close — and their visual mappings should look similar too.

---

## How it connects

Four related projects exploring sound from different angles.

```
Beepers              Signal Hunt           Chant                 Drift
───────              ───────────           ─────                 ─────
Build the signals    Classify them         Describe → generate   Generate from noise

                              Prism
                              ─────
                     See them — melody ↔ visual
```

- **Signal Hunt** provides the classification backbone — verifying what Prism generates
- **Drift** shares the spectrogram foundation — 2D representations of audio
- **Chant** provides text-conditioned sequences — Prism adds visual conditioning
- **Beepers** generates the source audio that Prism learns to see

---

## The audio-to-finance bridge

Latent spaces and cross-modal mapping transfer directly to financial domains.

| Prism concept | Financial application |
|---------------|---------------------|
| VAE on sequences | Learn "normal" transaction patterns, flag anomalies as high reconstruction error |
| Latent space clustering | Customer segmentation across products, channels, behaviours |
| Cross-modal mapping | Shared embeddings between text (reports, filings) and numbers (positions, risk) |
| Smooth interpolation | Generate synthetic but realistic data for GDPR-safe testing |
| Representation learning | Discover hidden structure in complex multi-dimensional data |

Learn it on melodies where you can hear and see the results. Apply it to data where the stakes are higher.

---

## What we built — Phase 1

A typed data pipeline that turns raw melody files into training-ready tensors.

- **Pydantic schemas** for melodies, notes, and 7 perceptual analysis dimensions (mood, energy, rhythm, imagery...)
- **Label-driven encoding** — each melody has semantic tags describing how it sounds and feels
- **PyTorch Dataset** pads, encodes, and splits the corpus reproducibly
- **Validation pipeline** — if a melody is malformed, it fails fast with a clear error

The goal: a foundation where every piece of data has a known shape and known labels before it reaches the model.

---

## What we built — Phase 2

A VAE that compresses melodies into a meaningful latent space, plus tooling to explore and extend it.

| Layer | What it does |
|-------|-------------|
| **VAE** | GRU encoder compresses a melody into a latent vector; decoder reconstructs it. Loss balances fidelity (MSE) with smoothness (KL divergence) |
| **Training** | Full loop with epoch tracking — loss decreases, best model selected automatically |
| **Augmentation** | Transpose melodies up/down, stretch/compress tempo — 3x corpus expansion |
| **Visualisation** | t-SNE scatter plots of latent space, interpolation between any two melodies |
| **Agent** | PydanticAI experiment agent — describe a training run in English, it configures and executes it. Works with local models (Ollama) or cloud (Claude, GLM) |

75 tests, strict type checking, all green.

---

## What we built — Phase 3

Validated data quality and switched from synthetic to real music.

- **Melody quality scoring** using established musicology features (Whyatt & Harrison 2026, based on FANTASTIC, jSymbolic, and other peer-reviewed toolboxes) — tonal clarity, stepwise motion, rhythm variability, pitch range
- **1,000 real MIDI files** imported from the Lakh Clean MIDI Dataset (real songs, real artists)
- **Comparison** — synthetic melodies scored higher but were *too clean* — algorithmically generated to tick boxes, not to capture genuine musical structure
- **Decision: train on real data** — reproducible pipeline downloads and imports from scratch

The quality scoring exposed a bias in the training data before it could poison the latent space.

---

## What's next

| Phase | Focus | Status |
|-------|-------|--------|
| **6** | PydanticAI agent enhancements | Experiment logging, hyperparam agent, multi-provider |
| **7** | Strands agent + pipeline automation | Model-driven agent loop, observability |
| **8** | FastMCP server + RAG memory | Expose pipeline as MCP tools, vector search over experiments |
| **9** | Personalised chromesthesia | Calibration UI, adapted palettes, reverse direction (image → melody) |
| **10** | Cross-modal refinements | Research-backed improvements from Sarno (2006), Hubbard (1996) |

---

## Status

| Done | What |
|------|------|
| ✓ | Chromesthesia research and inspiration docs |
| ✓ | Melody schema design (pitch, duration, 7 semantic dimensions) |
| ✓ | Pydantic data pipeline — loader, encoder, labels, PyTorch Dataset |
| ✓ | GRU-based VAE — encoder, decoder, reparameterisation, ELBO loss |
| ✓ | Training loop with epoch tracking and best-model selection |
| ✓ | Data augmentation — transposition, tempo scaling, corpus expansion |
| ✓ | Music theory validator — key coherence, intervals, rhythm, range |
| ✓ | 956 real MIDI files imported from Lakh Clean MIDI Dataset |
| ✓ | VAE retrained on real data — 5–7 latent clusters by mood/energy |
| ✓ | Generation quality above corpus average (0.698 vs 0.656) |
| ✓ | Interpolation smooth — min cosine similarity 0.927 |
| ✓ | Cross-modal head — melody latent → 5 visual parameters |
| ✓ | Brightness correlation r=0.71 (strongest signal) |
| ✓ | Rothko-style visualisation — melody → colour field painting |
| ✓ | PydanticAI experiment agent — multi-provider (Ollama/Claude/GLM) |
| | PydanticAI agent enhancements — experiment logging, hyperparam agent |
| | Strands agent — model-driven pipeline execution |
| | FastMCP server — expose pipeline as MCP tools |
| | Personalised chromesthesia — calibration, reverse direction |

*The hard part isn't the neural network. It's designing a representation that captures what music means — not just what it sounds like.*

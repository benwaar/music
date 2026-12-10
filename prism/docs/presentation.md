---
marp: true
theme: default
paginate: true
footer: github.com/benwaar/music — prism
style: |
  section {
    font-family: 'Segoe UI', system-ui, sans-serif;
    word-wrap: break-word;
  }
  section p, section li {
    font-size: 0.88em;
    line-height: 1.45;
  }
  footer {
    font-size: 0.45em;
    opacity: 0.4;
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

A VAE (variational autoencoder) that learns what melodies look like, inspired by chromesthesia.

---

## Chromesthesia — hearing colour

Some people genuinely see colour when they hear music. It's called **chromesthesia** — a form of synaesthesia where sound triggers a visual experience. A C major chord might look golden; a minor key might feel deep blue.

This isn't metaphor. Neuroscience research shows these cross-modal associations are consistent within individuals — the same person sees the same colours for the same sounds, every time. The mappings are personal but stable.

**The inspiration:** if the brain can build a bridge between sound and colour, can a neural network learn one too? Not by copying human mappings, but by discovering its own — from the structure of the music itself.

That's what Prism does.

---

## The vision

Multimodal AI translates between images, text, and audio through **latent spaces** — shared internal representations where meaning is encoded as geometry. That's how an LLM takes a sunset image and writes music inspired by it that just fits. Powerful, but opaque.

Prism makes this visible. We built a small neural network that compresses melodies into a 32-dimensional space we can inspect, walk through, and sample from. Then we mapped it to colour.

**What we proved:**
- Similar melodies cluster together by feel, not by notes
- A second network learned to translate melody feel into colour, brightness, and motion
- The same dimensions art historians found in Rothko's work emerged independently from the data

---

## The vision — what it looks like

![bg right:55% contain](images/demo_rothko.png)

Each melody produces a unique Rothko-style colour field painting.

**Where it goes:**
- Personalised chromesthesia — calibrate to how *you* experience sound ↔ colour
- Reverse direction — feed in a painting, get a melody back
- The pattern transfers to any cross-modal domain

---

A VAE (variational autoencoder) is a generative neural network that compresses data into a smooth, probabilistic latent space and reconstructs or generates new data from it. We trained one to compress melodies into a meaningful latent space, then mapped that space to visual parameters.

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

- **Pydantic schemas** — strict data contracts that define exactly what a melody looks like in code: pitch, duration, tempo, and 7 perceptual dimensions (mood, energy, rhythm, imagery...). If a field is missing or the wrong type, it fails immediately — not silently during training
- **Label-driven encoding** — each melody has semantic tags describing how it sounds and feels
- **PyTorch Dataset** pads, encodes, and splits the corpus reproducibly
- **Validation pipeline** — if a melody is malformed, it fails fast with a clear error

The goal: a foundation where every piece of data has a known shape and known labels before it reaches the model.

---

## The data — real melodies, real music

**Source:** 1,000 MIDI files from the [Lakh Clean MIDI Dataset](https://colinraffel.com/projects/lmd/) — a curated subset of real songs by real artists, widely used in music information retrieval research. Free, public, reproducible.

**What each melody contains:**
- **Notes** — pitch (C4, F#5, Bb3...) and duration in beats
- **Tempo** — beats per minute (40–300)
- **7 perceptual labels** — mood, energy, movement, character, imagery, rhythm, style. Auto-derived from the music using established musicology features (Whyatt & Harrison 2026)

**Why real data?** We started with synthetic melodies generated algorithmically. They scored *higher* on quality metrics — but they were too clean. Real music is messier, more varied, and more interesting.

**956 melodies survived validation.** Augmented to ~3,800 via transposition and tempo scaling.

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

- **Melody quality scoring** using established musicology features (Whyatt & Harrison 2026, based on FANTASTIC, jSymbolic, and other peer-reviewed toolboxes) — tonal clarity, stepwise motion, rhythm variability, pitch range
- **1,000 real MIDI files** imported from the Lakh Clean MIDI Dataset (real songs, real artists)
- **Comparison** — synthetic melodies scored higher but were *too clean* — algorithmically generated to tick boxes, not to capture genuine musical structure
- **Decision: train on real data** — reproducible pipeline downloads and imports from scratch

The quality scoring exposed a bias in the training data before it could poison the latent space.

---

## What we built — Agentic Track

Phases 6–8 added a full agentic layer on top of the ML pipeline. **255 tests, mypy clean.**

| Layer | Tool | What it does |
|-------|------|-------------|
| Agent framework | PydanticAI | Typed agents — experiment logging, hyperparam suggestion, structured I/O |
| Agent loop | Strands | Model-driven pipeline orchestration — the LLM decides what to run next |
| Tool server | FastMCP | ML pipeline exposed as 8 MCP tools — any LLM client can call them |
| Memory | RAG (sentence-transformers) | Semantic search over experiment history — avoids repeating failed configs |
| Observability | OpenTelemetry + Logfire | Every agent decision and tool call traced with gen_ai.* conventions |

---

## Agentic architecture

```
User request
    ↓
Strands Pipeline Agent (model-driven decisions)
    ↓
FastMCP Server (8 tools, 2 resources)
    ↓                              ↓
ML Pipeline                   RAG Memory
(load → train → evaluate     (search experiments,
 → cross-modal → generate)    avoid repeating configs)
    ↓
OTel traces (Logfire)
```

---

## What we learned

- **PydanticAI Harness SDK** replaces most custom agent infrastructure — SubAgents, Memory, and Logfire are built in, no manual wiring needed
- **Strands Graph pattern** recommended for multi-agent orchestration — not Swarm. Graph gives explicit state flow; Swarm is too unpredictable for ML pipelines
- **FastMCP v4.2.x** is production-ready — decorator tools, OAuth, pytest integration all work out of the box
- **Plain Python RAG** (sentence-transformers + cosine similarity) works at this scale — no vector DB needed, 50 experiments fit in memory
- Explainers: `explainers/pydantic-harness-sdk.md`, `explainers/strands-multi-agent-patterns.md`

---

## Demo

```bash
# MCP server — expose the pipeline
python -m prism.mcp.server

# Hyperparam suggestion — agent reads history, proposes next config
python -m prism.demo.suggest_hyperparams

# Pipeline tools — train and evaluate
python -m prism.demo.run_pipeline

# Search experiment memory
python -m prism.demo.search_memory "high learning rate experiments"
```

---

*The hard part isn't the neural network. It's designing a representation that captures what music means — not just what it sounds like.*

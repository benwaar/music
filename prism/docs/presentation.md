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

A small neural model (VAE variational autoencoder) that learns what melodies look like, inspired by chromesthesia.

---

## Chromesthesia — hearing colour

Some people genuinely see colour when they hear music. It's called **chromesthesia** — a form of synaesthesia where sound triggers a visual experience. A C major chord might look golden; a minor key might feel deep blue.

This isn't metaphor. Neuroscience research shows these cross-modal associations are consistent within individuals — the same person sees the same colours for the same sounds, every time.

**The research question:** if the brain can build a bridge between sound and colour, how does a learned musical map compare with music-theory rules?

---

## The vision — a map of musical "vibe"

Multimodal AI translates between images, text, and audio through **latent spaces** — shared internal maps where meaning sits as geometry. That's how an LLM takes a sunset image and writes music that fits. Powerful, but opaque.

Prism makes this inspectable. We built a compact model that compresses melodies into a 32-dimensional space we can plot, walk through, and compare against music-theory features.

**Early signals observed:**
- Similar melodies often group by feel, not just raw notes
- A visual head maps melody representations into colour, energy, and motion
- High-level visual dimensions echo art-historical descriptors — worth testing rigorously, not claiming as proof

---

## The vision — what it looks like

![bg right:55% contain](images/demo_rothko.png)

Each melody renders as a Rothko-style colour field painting in the browser.

**Where it goes:**
- Audit learned embeddings before any listener study
- Test whether personal chromesthesia aligns with model geometry
- Reverse direction: explore painting-to-melody mappings

---

## Inside the prism — the sketch-artist VAE

Think of a **VAE** (variational autoencoder) as a sketch artist with a tiny notebook: it squashes a melody down to shorthand notes, then redraws it from memory — leaving enough room to slide smoothly between songs.

The name comes from a prism splitting light; here we inspect melodies through a visual lens.

| Component | Plain-English Role |
|-----------|--------------------|
| **Encoder / decoder** | Compresses and reconstructs melody sequences |
| **Latent space** | Smooth "map of vibe" — similar pieces sit closer |
| **Visual head** | Translates vectors into colour, energy, and motion |
| **Data** | 956 validated Lakh MIDI melodies (~3,800 augmented) |
| **Inspiration** | Chromesthesia — sound-to-colour associations |

---

## Why a VAE?

A smooth latent space lets you move between ideas without hard-coded rules — useful for exploring cross-modal links and testing where models break.

- **Encode** — turn a melody into a compact coordinate
- **Decode** — redraw a melody from a coordinate
- **Interpolate** — blend two melodies smoothly along the map
- **Sample** — pick a new coordinate to generate a candidate melody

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

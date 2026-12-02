# Prism

LLMs already translate between images, text, and audio through internal latent representations. Prism is about understanding how — by building a small, inspectable one from scratch.

We train a Variational Autoencoder (VAE) on real melody data to learn a latent space we can plot, walk through, sample from, and measure. The intuition comes from [chromesthesia](https://en.wikipedia.org/wiki/Chromesthesia) — the synaesthetic perception where sound triggers colour — and later we'll explore that cross-modal mapping with our own model.

See [explainers/prism-vision.md](explainers/prism-vision.md) for the full concept.

## What we're learning

| Concept | What | Why it matters |
|---------|------|----------------|
| **VAE / latent space** | Compressed representations, KL divergence, reconstruction | How models organise knowledge internally — the same mechanism inside multimodal LLMs |
| **Embedding structure** | Clustering, interpolation, generation from latent space | Why similar inputs land near each other, and what that enables |
| **Cross-modal mapping** | Shared representations between audio and visual domains | How an LLM can take an image and produce music — the bridge is the latent space |
| **Representation learning** | Learned features vs hand-crafted ones | When to trust the model vs engineer the features |

### Agentic AI track (upcoming)

Once the ML PoC proves out, an agentic layer wraps the pipeline:

| Layer | Tool | Role |
|-------|------|------|
| Agent framework | PydanticAI | Typed agents with structured I/O |
| Agent loop | Strands | Model-driven decisions, not hardcoded scripts |
| Tool server | FastMCP | Expose the ML pipeline as MCP tools |
| Memory | LightRAG | Knowledge-graph RAG over experiment history |

See [explainers/phase2-pydantic-ai.md](explainers/phase2-pydantic-ai.md) for the agent framework.

## Data

956 real melodies from the Lakh MIDI Dataset, each with music-theory-grounded labels across mood, energy, movement, character, imagery, and rhythm. Augmented to ~3,800 via transposition and tempo scaling.

## Current state

**Phase 4 complete** — VAE trained on real data, latent space validated:
- t-SNE shows 5–7 distinct clusters by mood and energy
- Interpolation between contrasting melodies transitions smoothly
- Generated samples score above the corpus average on music theory validation
- Next: cross-modal head (melody → visual parameters)

See [PLAN.md](PLAN.md) for the roadmap and [LOG.md](LOG.md) for session history.

## Stack

- Python 3.11+, PyTorch
- Pydantic 2.x — data schemas and validation
- matplotlib — latent space visualisation
- melody-features — music theory analysis (Whyatt & Harrison 2026)

## Explainers

Each session produces concept explainers — one per ML/agentic concept, with real code from the project:

| Explainer | Concept |
|-----------|---------|
| [prism-vision](explainers/prism-vision.md) | The big picture — latent spaces, LLMs, chromesthesia |
| [phase4-generative-eval](explainers/phase4-generative-eval.md) | Evaluating generative models (reconstruction, generation, interpolation) |
| [phase4-training-loop](explainers/phase4-training-loop.md) | Batch training, train/val split, two-loss dynamics |
| [phase4-checkpointing](explainers/phase4-checkpointing.md) | Model checkpointing — state_dict save/load |
| [phase4-tsne-in-practice](explainers/phase4-tsne-in-practice.md) | Practical t-SNE — label mismatches, small corpus, proxies |
| [phase2-vae](explainers/phase2-vae.md) | Variational Autoencoder architecture |
| [phase2-latent-space](explainers/phase2-latent-space.md) | Latent space, t-SNE, interpolation |
| [phase2-gru](explainers/phase2-gru.md) | GRU encoder for sequential data |
| [phase2-data-augmentation](explainers/phase2-data-augmentation.md) | Data augmentation for music |
| [phase1-tensor-encoding](explainers/phase1-tensor-encoding.md) | Converting music to tensors |
| [phase1-schemas](explainers/phase1-schemas.md) | Schema-driven data pipelines |
| [phase1-dataset](explainers/phase1-dataset.md) | PyTorch Dataset interface |

## Sibling projects

| Project | ML domain | New skills |
|---------|-----------|------------|
| akesi | Classical ML (trees, regression, clustering) | Pydantic structured output, RAG, multi-provider LLM |
| signal-hunt | CNN, RNN, transfer learning, audio classification | — |
| drift | Diffusion models, U-Net, noise schedules | — |
| chant | LoRA fine-tuning, text-conditioned generation | — |
| beepers | 1-bit synthesis (Z80 → Rust VST3) | MCP server (Rust), knowledge corpus |

## Applications in finance

The same techniques apply to banking and fund management:

- **Fraud detection** — VAE learns "normal" transactions, flags anomalies via reconstruction error
- **Customer segmentation** — latent space clustering across products and channels
- **Synthetic data** — sample the VAE for realistic but privacy-safe transactions
- **Cross-modal mapping** — shared embeddings between text (reports) and numerical data (positions, risk)
- **Pipeline orchestration** — agent-driven ETL and model training
- **MCP tool servers** — standardised way to expose ML capabilities to any consumer

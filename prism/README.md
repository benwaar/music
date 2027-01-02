# Prism

LLMs already translate between images, text, and audio through internal latent representations. Prism is about understanding how — by building a small, inspectable one from scratch.

We train a Variational Autoencoder (VAE) on real melody data to learn a latent space we can plot, walk through, sample from, and measure. The intuition comes from [chromesthesia](https://en.wikipedia.org/wiki/Chromesthesia) — the synaesthetic perception where sound triggers colour — and later we'll explore that cross-modal mapping with our own model.

**[Live demo](https://benwaar.github.io/music/prism/)** — pick a melody and watch the model paint it (runs in-browser via ONNX Runtime WASM).

> **Research draft (in progress):** Framing a *Journal of New Music Research* (JNMR) diagnostic note comparing GRU-VAE latent geometries against `melody-features` under leakage-free splits and augmentation/KL ablations — see [DRAFT.md](docs/draft-paper-auditing-learned-vs-theory-driven-melody-spaces.md) (open to collaborators).

See [explainers/prism-vision.md](explainers/prism-vision.md) for the full concept.

## Concepts covered

| Concept | What | Why it matters |
|---------|------|----------------|
| **VAE / latent space** | Compressed representations, KL divergence, reconstruction | How models organise knowledge internally — the same mechanism inside multimodal LLMs |
| **Embedding structure** | Clustering, interpolation, generation from latent space | Why similar inputs land near each other, and what that enables |
| **Cross-modal mapping** | Shared representations between audio and visual domains | How an LLM can take an image and produce music — the bridge is the latent space |
| **Representation learning** | Learned features vs hand-crafted ones | When to trust the model vs engineer the features |

### Agentic AI track

An agentic layer wraps the ML pipeline, built across Phases 6–8:

| Layer | Tool | What it does |
|-------|------|-------------|
| Agent framework | PydanticAI | Experiment logging, hyperparam suggestion, structured I/O |
| Agent loop | Strands | Model-driven pipeline orchestration with 5 tool functions |
| Tool server | FastMCP | 8 MCP tools + 2 resources, stdio + HTTP transports |
| Memory | RAG (sentence-transformers) | Semantic search over experiment history |
| Observability | OpenTelemetry + Logfire | gen_ai.* traces on every agent decision and tool call |

See [explainers/pydantic-harness-sdk.md](explainers/pydantic-harness-sdk.md) and [explainers/strands-multi-agent-patterns.md](explainers/strands-multi-agent-patterns.md).

## Data

956 real melodies from the Lakh MIDI Dataset, each with music-theory-grounded labels across mood, energy, movement, character, imagery, and rhythm. Augmented to ~3,800 via transposition and tempo scaling.

## Current state

**Phase 8 complete** — full agentic pipeline operational:
- PydanticAI agent suggests hyperparams based on experiment history
- Strands agent orchestrates the full pipeline (model-driven, not scripted)
- FastMCP server exposes 8 tools — any MCP client can call the pipeline
- RAG memory avoids repeating failed experiments via semantic search
- 255 tests, strict type checking, all green

Next: Phase 9b (personalised chromesthesia) or Phase 10 (browser export).

See [PLAN.md](PLAN.md) for the roadmap and [LOG.md](LOG.md) for session history.

## Stack

- Python 3.11+, PyTorch
- Pydantic 2.x — data schemas and validation
- matplotlib — latent space visualisation
- melody-features — music theory analysis (Whyatt & Harrison 2026)
- PydanticAI — typed agent framework with structured output
- Strands Agents — model-driven agent loop (AWS)
- FastMCP — MCP protocol server
- sentence-transformers — embedding-based RAG memory
- OpenTelemetry + Logfire — agent observability

## Demo

```bash
# Pipeline tools demo — load, train, evaluate, cross-modal
python -m prism.demo.run_pipeline

# Hyperparam suggestion — agent reads history, proposes next config
python -m prism.demo.suggest_hyperparams

# Search experiment memory
python -m prism.demo.search_memory "high learning rate experiments"

# MCP server — expose the pipeline to any LLM client
python -m prism.demo.mcp_server
```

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
| [pydantic-harness-sdk](explainers/pydantic-harness-sdk.md) | PydanticAI Harness SDK — capabilities mapped to Prism phases |
| [strands-multi-agent-patterns](explainers/strands-multi-agent-patterns.md) | Strands multi-agent patterns — agent-as-tool, workflow, graph, swarm |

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

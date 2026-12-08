# The Agentic Stack — What Each Layer Does and Why

## The five layers

Each layer solves a different problem. You don't need all of them for every project — but understanding what each one does helps you pick the right tool.

---

### 1. Agent Framework: PydanticAI

**Problem it solves:** You want an LLM to produce structured, validated output — not freeform text. PydanticAI wraps a model call in a typed schema, validates the response, and surfaces errors early.

**What Prism uses it for:** The experiment agent parses a natural-language request ("train with small latent dim, low lr") into a `TrainingRequest` dataclass, then hands validated config to the training pipeline.

**Key pattern:** `Agent[None, TrainingRequest]` — the LLM is the parser, Pydantic is the contract.

**Code pointer:** `prism/agents/experiment.py`

---

### 2. Agent Loop: Strands

**Problem it solves:** You want the model to decide *what to call next* based on what it just learned. PydanticAI scripts the flow in your code; Strands hands that decision to the model.

**How it differs from PydanticAI:** PydanticAI = typed I/O, you orchestrate. Strands = the model reads available tools and chooses the sequence.

**What Prism uses it for:** The pipeline agent runs `load_corpus → suggest_next_experiment → train_model → evaluate_model → cross_modal_map` in model-driven order. The model decides how to respond to tool results.

**Code pointer:** `prism/strands/agent.py`

---

### 3. Tool Server: FastMCP

**Problem it solves:** Your tools are Python functions. Any LLM client — Claude, Cursor, your own agent — can call them only if they speak the same protocol. FastMCP wraps your functions as MCP tools; any compliant client can discover and invoke them without knowing your internals.

**What Prism uses it for:** 8 tools (load data, train, evaluate, cross-modal map, generate melody, search memory, remember experiment, experiment history) and 2 resources (corpus metadata, experiment history snapshot). Served over stdio or HTTP.

**Code pointer:** `prism/mcp/server.py`

---

### 4. Memory: RAG

**Problem it solves:** Each agent session starts blank. RAG persists a searchable record of past experiments so the agent can say "this config was tried before — here are the results."

**What Prism uses it for:** `ExperimentMemory` embeds each experiment as text (`latent_dim=16 hidden_dim=64 lr=1e-3 best_loss=0.4231`), stores the vector, and returns the top-k most similar logs for a natural-language query.

**Why plain Python, not a vector DB:** Prism has tens of experiments, not millions. `sentence-transformers` + numpy cosine similarity loads in milliseconds, has no service to run, and serialises to a single JSON file.

**Code pointer:** `prism/mcp/memory.py`

---

### 5. Observability: OpenTelemetry

**Problem it solves:** Agent decisions are invisible. When the model picks the wrong tool or a training run silently fails, you need a trace — not a stack trace, a decision trace.

**What Prism uses it for:** Every Strands tool call is wrapped in a span with `gen_ai.*` semantic conventions (`gen_ai.system`, `gen_ai.request.model`, `gen_ai.operation.name`). Console exporter in dev; Logfire in production.

**Code pointer:** `prism/strands/observability.py`

---

## How they connect

```
 User request
      │
      ▼
 ┌──────────────┐    structured    ┌────────────────┐
 │  PydanticAI  │ ───output──────▶ │  Training Loop │
 │  (experiment │                  │  (PyTorch VAE) │
 │   agent)     │                  └────────────────┘
 └──────────────┘
      │ or
      ▼
 ┌──────────────┐    tool calls    ┌────────────────┐
 │   Strands    │ ◀──────────────▶ │   MCP Server   │
 │  (pipeline   │                  │   (FastMCP)    │
 │   agent)     │                  │                │
 └──────────────┘                  │  reads/writes  │
      │                            │  ┌──────────┐  │
      │ OTel spans                 │  │   RAG    │  │
      ▼                            │  │  memory  │  │
 ┌──────────────┐                  │  └──────────┘  │
 │  Logfire /   │                  └────────────────┘
 │  Console     │
 └──────────────┘
```

---

## When to use what

| You need... | Use | Not |
|---|---|---|
| Typed LLM I/O with validation | PydanticAI | Strands (no output schema) |
| Model decides what to run next | Strands | PydanticAI (you script the flow) |
| Expose tools to any LLM client | FastMCP | Direct function calls |
| Remember across sessions | RAG memory | In-context stuffing |
| Debug agent behaviour | OTel + Logfire | Print statements |

---

## What transfers

These five layers appear in almost every production ML agent: a typed framework for structured I/O, a loop framework for model-driven decisions, a protocol server for tool exposure, a memory layer for persistence, and observability for debugging. The specific tools (PydanticAI, Strands, FastMCP) are swappable — the layer model is not. Any ML pipeline — data ingestion, fine-tuning, evaluation, retrieval — benefits from the same separation.

---

## Further reading

- [PydanticAI Harness SDK](pydantic-harness-sdk.md) — capability mapping, what the Harness adds on top of PydanticAI
- [Strands Multi-Agent Patterns](strands-multi-agent-patterns.md) — the four orchestration patterns and when Prism uses each

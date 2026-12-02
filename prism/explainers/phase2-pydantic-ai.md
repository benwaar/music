# Phase 2 — PydanticAI Agent Framework

## What it is

PydanticAI is a typed Python framework for building LLM agents. Its key design decision: **the agent's output is a Pydantic model**. You declare what structured data you want, and the framework handles prompting, parsing, and validation. You get type safety from request to response, with mypy-checkable types throughout.

Where raw LLM calls return strings you have to parse yourself, PydanticAI gives you a contract: the agent either returns a valid instance of your output type, or raises an error. No regex scraping, no ad-hoc JSON parsing.

---

## How it works in this project

The experiment agent (`prism/agents/experiment.py`) uses PydanticAI to convert a natural-language training request into a typed `TrainingRequest`.

**Define the output schema** — a plain Pydantic model with defaults and constraints:

```python
class TrainingRequest(BaseModel):
    latent_dim: int = Field(default=32, ge=2, description="Latent space dimension")
    hidden_dim: int = Field(default=128, ge=8, description="GRU hidden dimension")
    lr: float = Field(default=1e-3, gt=0, description="Learning rate")
    epochs: int = Field(default=10, ge=1, description="Training epochs")
    kl_weight: float = Field(default=1.0, ge=0, description="KL-divergence weight")
    notes: str = Field(default="", description="Free-text experiment notes")
```

The `Field` constraints (`ge=2`, `gt=0`) are enforced by Pydantic — an LLM that returns `latent_dim: 1` will trigger a validation error.

**Create the agent** — bind an LLM model and an output type:

```python
agent: Agent[None, TrainingRequest] = Agent(
    model=_model,
    output_type=TrainingRequest,
    system_prompt=_SYSTEM_PROMPT,
)
```

The two type parameters are `[DepsType, OutputType]`. `None` means no injected dependencies; `TrainingRequest` is the structured output. The type annotation is not just documentation — mypy uses it.

**Run the agent** — await, unpack, use the validated output directly:

```python
run_result = await agent.run(request)
parsed: TrainingRequest = run_result.output   # fully typed, validated
config = VAEConfig(training=TrainingConfig(latent_dim=parsed.latent_dim, ...))
```

No `json.loads`, no `.get("latent_dim", 32)`, no `int(result["epochs"])`. The output is already a valid, typed `TrainingRequest`.

**Provider abstraction** (`prism/agents/provider.py`) — the agent is model-agnostic. `get_model()` reads `PRISM_PROVIDER` from `.env` and returns the right PydanticAI `Model` object — Ollama (local), Claude (via Anthropic), or GLM (via OpenAI-compatible gateway). The agent code never knows which provider is active.

---

## Comparison to alternatives

| Approach | Structured output | Type safety | Multi-provider |
|----------|-----------------|-------------|---------------|
| Raw `anthropic` SDK | Manual parse | No | No — single provider |
| LangChain | Via `PydanticOutputParser` | Partial | Yes |
| Instructor | Schema-driven, multi-provider | Good | Yes |
| **PydanticAI** | Native — output_type | Full mypy support | Yes |

PydanticAI is designed specifically for typed output from first principles — not bolted onto a chain abstraction. For structured ML config extraction this is the clearest fit.

---

## Key takeaways

- PydanticAI agents declare their output type as a Pydantic model — no manual JSON parsing.
- Field constraints (`ge`, `gt`, `le`) enforce valid ranges on LLM output at the Pydantic layer.
- `Agent[DepsType, OutputType]` is fully typed — the return value of `agent.run()` is mypy-verified.
- Provider selection is external to the agent — swap Ollama for Claude by changing one env var.
- The system prompt should describe the task; the schema describes the shape of the answer. Keep them separate.

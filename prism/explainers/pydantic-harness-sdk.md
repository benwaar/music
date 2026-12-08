# PydanticAI Harness SDK — What It Means for Prism

## What is it?

Pydantic AI Harness (`pydantic-ai-harness`) is the official capability library
built on top of `pydantic-ai`. Where `pydantic-ai` gives you the agent loop,
models, tools, and structured output, the Harness SDK adds everything needed
for long-running autonomous work: file and shell toolsets, cross-session memory,
sub-agent delegation, context compaction, and durable execution. Everything is
packaged as a **capability** — a self-contained unit you drop into
`capabilities=[...]` on any agent. The SDK also ships two ready-made agents
(`Coder`, `Researcher`) built from those same primitives.

---

## Capabilities

| Capability | What it does | Prism phase | Replaces custom build? |
|---|---|---|---|
| `SubAgents` | Exposes a `delegate_task(agent_name, task)` tool; wires usage limits, forwards deps, keeps delegate history separate from parent | 9 | Yes — planned custom delegation tool |
| `Memory` + `FileMemoryStore` | Cross-session persistent notebook (Markdown files); 4 tools: write, read, delete, search; injected as context block each run | 8 | Yes — replaces custom RAG memory store (no vector DB needed for Prism's scale) |
| `pydantic-graph` | Typed async state machine (nodes, edges, `GraphRunContext`); agents expose their loop via `agent.iter()` | 9 | Partially — replaces custom pipeline orchestration; keep for explicit state machines |
| `Caching` capability | Instructs Anthropic/others to cache the stable prefix (instructions + tools) | 6 | Yes — saves cost on repeated runs with same system prompt |
| `ClearToolResults` | Compacts long tool result histories to prevent context blowout on extended runs | 7 | Yes — planned manual context trimming |
| `ToolOutputLimits` | Bounds the character count of tool outputs per step | 7 | Yes — planned output truncation logic |
| `FileSystem` + `Shell` | File read/write/edit/list/grep and persistent shell; used by `Coder` | 7 | Yes — replaces custom pipeline runner for training scripts |
| `RepoContext` | Loads repo instructions at run start (e.g. CLAUDE.md / PLAN.md) | 6 | Yes — planned instruction injection |
| `WebSearch` / `WebFetch` | Search + fetch as agent tools | 8 | Yes — covers web research leg of RAG |
| Pydantic Evals | Code-first eval framework; grades final output and tool call trajectory; LLM-as-judge; span-based OTel eval | 7 | Yes — replaces manual eval harness |
| Pydantic Logfire | OTel tracing: every model call, tool call, retry, token count as a trace; `logfire.instrument_pydantic_ai()` | 7 | Yes — replaces custom OTel wiring |

---

## Recommendations by phase

### Phase 6: PydanticAI Agent Enhancements

- Add `capabilities=[Caching()]` to Prism's existing agent — zero-effort prompt
  caching against Anthropic.
- Add `RepoContext` so the agent picks up `PLAN.md` / `NEXT.md` automatically
  without manual instruction injection.
- Replace any hand-rolled tool output trimming with `ToolOutputLimits`.

### Phase 7: Strands Agent + Pipeline Automation

- **Logfire** replaces the custom OTel wiring planned for the pipeline runner.
  Two lines: `logfire.configure()` + `logfire.instrument_pydantic_ai()`.
- **Pydantic Evals** replaces the manual eval harness. Use span-based evaluators
  to grade the training pipeline's tool call sequence, not just final output.
- Strands remains relevant if its Bedrock-native toolset or state persistence
  model offers something the Harness doesn't — but `FileSystem` + `Shell` +
  `ClearToolResults` already cover the pipeline-runner use case without Strands.

### Phase 8: FastMCP Server + RAG Memory

- `Memory(FileMemoryStore(...))` covers cross-session memory at Prism's scale
  (latent analysis notes, experiment findings). No vector DB needed unless
  retrieval has to be semantic at scale.
- `WebSearch` + `WebFetch` cover web research without a custom MCP server for
  that leg.
- **FastMCP** is still worth building if Prism needs to expose its VAE/encoder
  as a reusable tool service to other agents (e.g. a Phase 9 orchestrator calling
  back into Prism's inference). That use case isn't covered by the Harness.

### Phase 9: Multi-Agent Orchestration

- `SubAgents` is the right primitive for the orchestrator→specialist pattern.
  Pass a list of named agents; it handles delegation, usage threading, and
  prompt-cache-friendly system prompt listing.
- `pydantic-graph` is the right tool when control flow is the hard part —
  explicit state machines with typed nodes and resumable transitions. Use it for
  the cross-modal pipeline graph (audio→latent→visual→feedback) where explicit
  state visibility matters.
- Use `pydantic-graph` via `agent.iter()` for step-level introspection rather
  than building a custom graph runner.

---

## Still build custom

- **Prism-specific tools** — chord detector, VAE encoder/decoder, spectrogram
  renderer. The Harness provides the shell, not the domain logic.
- **FastMCP server** (Phase 8) — if Prism's inference needs to be callable by
  external agents, the Harness doesn't expose a service endpoint.
- **Experiment logger** — the structured `ExperimentLog` dataclass and its
  Logfire integration are Prism-specific; Logfire records spans but doesn't
  author domain schemas.
- **Training loop orchestration** — the Harness `Shell` capability can run
  training scripts, but the logic for watching loss curves, triggering
  checkpoints, and deciding when to stop is still custom.

---

## References

- [Pydantic AI Harness overview](https://ai.pydantic.dev/harness/) — capabilities table, layer model, Coder/Researcher agents
- [Multi-agent applications](https://ai.pydantic.dev/multi-agent-applications/) — SubAgents, delegation, pydantic-graph tier
- [Memory capability](https://ai.pydantic.dev/harness/memory/) — notebook model, FileMemoryStore, search tools
- [pydantic-graph](https://ai.pydantic.dev/graph/) — node/edge/state API, GraphRunContext
- [Pydantic Evals](https://ai.pydantic.dev/evals/) — span-based and agentic trajectory evaluators
- [Pydantic Logfire — PydanticAI integration](https://logfire.pydantic.dev/docs/integrations/pydantic-ai/) — OTel trace structure, usage tracking

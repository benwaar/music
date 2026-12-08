# Strands Multi-Agent Patterns — Which One for Prism?

> The Strands docs describe **four** patterns, not three. All four are covered below.
> Source: [strandsagents.com/docs/user-guide/sdk/multi-agent/multi-agent-patterns/](https://strandsagents.com/docs/user-guide/sdk/multi-agent/multi-agent-patterns/)

---

## The four patterns

### 1. Agent-as-Tool

A specialist agent is passed directly into another agent's `tools=[]` list.
The orchestrator LLM reads the specialist's `description` and calls it on demand — same
as any other tool call. No new SDK primitive.

```python
specialist = Agent(name="trainer", description="Trains the VAE model.", ...)
orchestrator = Agent(tools=[specialist], ...)
orchestrator("Run a training sweep over lr=[1e-3, 1e-4]")
```

Use when: one prompt is doing too many jobs and a focused sub-agent can handle one slice.

### 2. Workflow in Your Code

Your application code calls agents in a defined sequence, passes results between them,
and owns all error handling. No SDK orchestrator — just Python `if`/`for`/`try`.

```python
raw   = data_agent("Load melodies")
model = train_agent(f"Train VAE on: {raw}")
score = eval_agent(f"Evaluate: {model}")
```

Use when: the order is fixed, your code decides what runs next, and you want full
control over retries and failures.

### 3. Graph

Agents are nodes; you define the edges. Edges can be unconditional (always run) or
conditional (route on what a node returned). Supports parallel branches and cycles.
State is a shared object all nodes can read and write.

```python
graph = Graph(state=PrismState)
graph.add_node("load",  data_agent)
graph.add_node("train", train_agent)
graph.add_node("eval",  eval_agent)
graph.add_edge("load", "train")
graph.add_conditional_edge("train", route_on_loss, {"good": "eval", "retry": "train"})
await graph.run(start="load")
```

Use when: execution is DAG-shaped, you need parallel stages, or conditional branching
(e.g. retry training if loss too high).

### 4. Swarm

A pool of specialist agents that autonomously hand off to one another. The developer
provides the pool; agents decide who goes next. Shared context and working memory across
the team.

Use when: the problem benefits from collaborative exploration with no fixed order — e.g.
agents that can escalate to each other dynamically.

---

## Comparison table

| Pattern | How path is decided | Best for | Prism fit | Complexity |
|---|---|---|---|---|
| Agent-as-Tool | LLM picks specialist per query | Add a focused expert to one agent | Phase 7 pipeline runner | Low |
| Workflow in code | App logic | Fixed-sequence pipelines, full error control | Phase 7 now | Low |
| Graph | Developer-defined edges | Parallel stages, conditional retry loops | Phase 9 orchestration | Medium |
| Swarm | Agents hand off autonomously | Exploration, no fixed order | Unlikely for Prism | High |

---

## Recommendation for Prism

### Phase 7 (current): Pipeline automation

**Use Workflow in your code.**

The Prism pipeline is a fixed sequence — load → train → eval → cross-modal.
Your Python code already owns that order. Wrapping each stage in an agent and
calling them sequentially is the simplest upgrade that adds LLM reasoning without
introducing an SDK orchestrator. Error handling stays in Python `try/except`.

### Phase 9 (future): Multi-agent orchestration

**Use Graph.**

By phase 9 the pipeline has at least three specialist agents (data agent, training
agent, analysis agent) that benefit from:

- **Parallel execution** — data loading and config prep can run at the same time.
- **Conditional retry** — if eval loss is above threshold, route back to training
  with updated hyperparams.
- **Shared state** — all nodes write to a `PrismState` object so results accumulate.

A `Graph` expresses this as typed nodes + edges rather than nested `if` chains in
application code. The developer (you) keeps full control over the execution path.

Swarm is a poor fit: Prism's pipeline is ordered and deterministic — autonomous
handoffs would add unpredictability with no benefit.

---

## vs PydanticAI pydantic-graph

| | Strands Graph | pydantic-graph |
|---|---|---|
| State typing | `TypedDict` / dataclass via SDK | Typed `BaseModel` nodes + `GraphRunContext` |
| Edges | Developer-defined SDK API | Python type annotations (node returns next node type) |
| Cycles | Yes | Yes |
| Agent loop | Each node is a Strands `Agent` | Each node is any async function |
| Integration | Strands tools, providers, MCP | PydanticAI agents, Logfire tracing |
| When to use | Already on Strands; want DAG with parallel branches | Already on PydanticAI; want typed state machine with full Pydantic ecosystem |

Prism already plans both stacks. Use **Strands Graph** when the pipeline is
agent-driven (each node needs an LLM). Use **pydantic-graph** when nodes are plain
Python logic with structured state transitions.

---

## References

- [Choose a multi-agent pattern](https://strandsagents.com/docs/user-guide/sdk/multi-agent/multi-agent-patterns/)
- [Agents as Tools](https://strandsagents.com/docs/user-guide/sdk/multi-agent/agents-as-tools/)
- [Workflow in your code](https://strandsagents.com/docs/user-guide/sdk/multi-agent/workflow/)
- [Graph pattern](https://strandsagents.com/docs/user-guide/sdk/multi-agent/graph/)
- [Swarm pattern](https://strandsagents.com/docs/user-guide/sdk/multi-agent/swarm/)
- [Multi-Agent Orchestration Patterns (DeepWiki/samples)](https://deepwiki.com/strands-agents/samples/6.1-multi-agent-orchestration-patterns)

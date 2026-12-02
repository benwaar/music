# NEXT — Phase 6: PydanticAI Agent Enhancements

**Checkpoint: can an agent run experiments and learn from results?**

We have a basic PydanticAI experiment agent from Phase 2. Now that the ML pipeline is proven end-to-end, enhance the agent to log results, pick hyperparams, and work across providers.

## Setup

- [ ] Activate venv: `source .venv/bin/activate`
- [ ] Create branch: `feature/no-ticket-phase6-pydantic-agent`
- [ ] Install deps: `./run.sh pip install -e ".[dev]"`
- [ ] Confirm Phase 5 gate: `./run.sh pytest tests/ && ./run.sh mypy prism/`
- [ ] Confirm multi-provider config exists: check `.env` for Ollama + gateway settings

---

## Agent 1: Experiment Logger (parallel)

Serialise experiment results to JSON after each pipeline run.

- [ ] `prism/agent/experiment_log.py` — Pydantic schema for experiment results (config, metrics, timestamps)
- [ ] Save/load from `_data/experiments/` as timestamped JSON files
- [ ] Tests written

---

## Agent 2: Hyperparam Agent (sequential — after 1)

PydanticAI agent that reads past experiment logs and suggests next hyperparams.

- [ ] `prism/agent/hyperparam_agent.py` — PydanticAI agent with structured output
- [ ] Agent reads experiment history, identifies best-performing configs
- [ ] Agent proposes next experiment (learning rate, hidden dims, epochs)
- [ ] Tests written

---

## Agent 3: Multi-Provider Testing (parallel)

End-to-end test of Ollama local + Claude gateway.

- [ ] Test agent works with Ollama (local)
- [ ] Test agent works with Claude via gateway
- [ ] Fallback behaviour when a provider is unavailable
- [ ] Provider switching documented

---

## Done when

- [ ] Experiment results serialised to JSON after each run
- [ ] Agent suggests hyperparams based on past results
- [ ] Multi-provider tested (Ollama + Claude gateway)
- [ ] `pytest tests/` all green
- [ ] `mypy prism/` clean

# Prism — CLAUDE.md

## Project

Cross-modal ML study project: autoencoder/VAE on melody data with cross-modal audio→visual mapping. Personal learning project — never reference production/business projects in this repo.

## Stack

- Python 3.11+
- PyTorch
- Pydantic 2.x — data schemas and validation
- JSON melody data in `data/melodies/`

## Agentic stack (upcoming)

- PydanticAI — typed agent framework (Phase 3)
- Strands — model-driven agent loop (Phase 4)
- FastMCP — MCP protocol server (Phase 5)
- LightRAG — knowledge-graph RAG, plain Python vector search first (Phase 5)
- Instructor — structured LLM output with multi-provider fallback
- Multi-provider: Ollama (local), Claude + GLM (via gateway), config in `.env`

## Conventions

- Use `pyproject.toml` for project config (not setup.py)
- Source code in `prism/` package
- Tests in `tests/` using pytest
- Type hints on all function signatures
- Functional style preferred over classes (except PyTorch nn.Module)
- Run tests: `./run.sh pytest tests/`
- Run type checks: `./run.sh mypy prism/`
- Venv commands: prefix with `./run.sh` (activates `.venv` without permission prompts)

## Structure

```
prism/           — source package
  data/          — data loading and tensor encoding
  models/        — VAE and cross-modal head
  schemas/       — Pydantic models (melody, config, results)
  viz/           — latent space visualisation
tests/           — pytest tests
data/            — raw melody JSONs and suno prompts
docs/            — conceptual docs extracted from eno project
explainers/      — ML/agentic concept explainers (one per concept, added each session)
scripts/         — melody generation and corpus validation
```

## Key Data

- Melody JSONs: `{ title, tempo, analysis: { mood, style, energy, movement, character, imagery, rhythm }, notes: [{ note, beats }] }`
- Note format: string pitch names (C4, F#4, Bb5, Rest) with beat duration floats
- 59 labelled melody files, plus test fixtures
- Label vocab: 159 dimensions across 7 analysis fields (multi-hot encoding)

## Session workflow

Use `/study` skill: `setup` for pre-flight, `next` to execute NEXT.md. End-of-session steps include code review (subagent) and explainer review/creation.

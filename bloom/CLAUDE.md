# Bloom — CLAUDE.md

## Project

GAN study project: audio domain translation (chiptune→production) then tabular data synthesis. Personal learning project — never reference production/business projects in this repo.

## Stack

- Python 3.11+
- PyTorch
- torchaudio / librosa — spectrogram processing
- Pydantic 2.x — data schemas and validation
- Spectrogram data in `_data/segments/`

## Conventions

- Use `pyproject.toml` for project config (not setup.py)
- Source code in `bloom/` package
- Tests in `tests/` using pytest
- Type hints on all function signatures
- Functional style preferred over classes (except PyTorch nn.Module)
- Run tests: `./run.sh pytest tests/`
- Run type checks: `./run.sh mypy bloom/`
- Venv commands: prefix with `./run.sh` (activates `.venv` without permission prompts)

## Structure

```
bloom/           — source package
  data/          — data loading and spectrogram processing
  models/        — GAN architectures (vanilla, CycleGAN, pix2pix, CTGAN)
  schemas/       — Pydantic models (config, results)
  viz/           — spectrogram and training visualisation
tests/           — pytest tests
_data/           — downloads, WAV segments, spectrograms (gitignored)
_tools/          — built chip renderers, e.g. sidplayfp (gitignored)
docs/            — conceptual docs
explainers/      — ML concept explainers (one per concept, added each session)
scripts/         — data collection and preprocessing
```

## Session workflow

- `/next` — execute NEXT.md (spawn agents, build, test, code review, explainers)
- `/setup` — end-of-session tidy (NEXT.md → LOG.md, update PLAN.md, prep next NEXT.md)

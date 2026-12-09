# CLAUDE.md — Music AI Lab

## Projects

| Project | What | Status |
|---------|------|--------|
| signal-hunt | Audio classifier — CNNs, chord detection, browser inference | ✅ |
| chant | Text-to-music — LoRA fine-tuning, structured LLM output | ✅ |
| beepers | Chip audio — Z80 ASM, Rust port, 1-bit synthesis | ✅ |
| drift | Diffusion models — generative audio | ✅ |
| prism | Cross-modal music — VAE latent space, visual↔audio mapping | ✅ |
| bloom | Chip-audio style transfer — GANs, CycleGAN, spectrogram domain | 🔧 |

## Folder conventions

```
<project>/
  explainers/   — reusable concept explanations (map to games repo corpus entries)
  docs/         — project-specific walkthroughs, phase guides, reference cards
  model/        — training code (signal-hunt)
```

**Explainers vs docs:** explainers teach a technique through project code — they're reusable and each should map to a corpus concept in the games repo's latent-space. Docs are project-specific narratives (phase walkthroughs, architecture decisions, data surveys) that only make sense in context.

## Latent-space corpus

The knowledge corpus lives in the [games repo](../games/latent-space/corpus/). It cross-references explainers from both this repo and the games repo.

- `npm run gaps` (in games/latent-space/) — shows which concepts have explainers and which don't
- When adding an explainer here, check if a matching corpus concept exists; create one if not
- Domain tags (`music`, `audio`, `foundations`) flag which concepts relate to this repo's projects

## Sibling repos

- [games](../games/) — game AI projects (lipu, akesi) + latent-space corpus + shared explainers

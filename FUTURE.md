# Future — Music AI Lab Ideas for 2027

What to build next, ranked by learning value.

## Priority order

`[DATASIM]` = synthetic data simulation track. Do these first.

1. **Bloom Phase 4 — Tabular GAN fundamentals (CTGAN)** `[DATASIM]` `new: Tabular synthesis` — mode-specific normalisation, conditional vector, mixed categorical + continuous columns. The core of simulating data. Plan: `bloom/PLAN.md`.

2. **Bloom Phase 5 — Advanced tabular synthesis (CTAB-GAN, T-VAE-GAN) + evaluation** `[DATASIM]` `new: Synthetic data quality` — compare architectures; statistical similarity, ML utility, privacy (membership inference), edge case coverage. Evaluation is the part that makes it usable at work.

3. **Bloom Phase 3 — Conditional GAN (cGAN)** `[DATASIM]` `strengthens: GAN` — conditioning on labels. Next up in `bloom/NEXT.md`, and the idea behind CTGAN's conditional vector, so it also feeds items 1 and 2. Do it first if you want the roadmap order.

4. **Drift M11 — Latent diffusion (VQ-VAE)** `[DATASIM]` `new: Latent Diffusion` — combines VAE (prism) and diffusion (drift) into the technique behind Stable Diffusion and AudioLDM. The other main generative route to synthetic data. Directly relevant to production systems.

5. **Refract — learned tone/colour mapping** `new: Learned tone/colour mapping (MLP / LUT)` — small MLP or LUT turns one photograph into abstract art, then image features drive pitch and gates. Teaches smoothness vs fit regularisation and fast deterministic inference. Small scope; feeds prism, beepers, chant and drift. Lives in the sibling `art` repo (`art/refract`).

6. **Drift M10 — Web demo** `strengthens: Edge deployment, Distillation` — ships drift to the browser like prism and signal-hunt. Requires model distillation (12M → 2–3M params).

7. **Drift M8 — Cross-feed (visual → audio → visual)** `strengthens: Cross-modal` — the full sensory loop. Photographs as diffusion seeds, audio as visual art input.

8. **Chant — real-time streaming inference** `new: Streaming inference` — generate tokens incrementally, render via Web Audio as they arrive. Small scope, high demo value.

9. **Drift — HiFi-GAN vocoder** `new: Neural Vocoder` — replace Griffin-Lim to remove metallic artefacts. Practical improvement to every audio demo.

10. **Chant — browser demo** `strengthens: Edge deployment` — ONNX export of the LoRA-adapted model. Follows the established signal-hunt/prism pattern.

# Future — Drift

Ideas for expanding the project beyond M7. Not planned, not prioritised — just captured.

## M8 — Cross-feed (visual → audio → visual)

Feed images into the diffusion model as starting tensors instead of Gaussian noise. Full loop: photograph → art → spectrogram seed → chip-tune → spectrogram → art.

- Visual → Audio: Natural Noise output resized to spectrogram dimensions as drift seed
- Photo → Audio: raw photograph normalised to [-1, 1], denoised into chip-tune
- Transfer functions: linear, sigmoid, histogram equalisation — different mappings = different sonic character
- Audio → Visual: field recording spectrogram fed into the visual banding process
- Full loop: compare input photograph to output visual after the round trip

## M9 — Creative studio

Batch generation, reproducible seeds, preview grids, curation workflow. Go from "I have a photograph" to "I have 3 curated chip-tune samples" in one session.

- `drift sample --from-image photo.jpg --n 20 --strengths 0.2,0.4,0.6`
- `--transfer linear|sigmoid|wave|posterize|histeq`
- Preview grid: spectrograms + playlist in one image
- Curation: `drift pick batch/ --keep 0,3,7`
- JSON sidecar per sample for reproducibility

## M10 — Web demo (browser, client-side)

ONNX Runtime Web + WebGPU. Distil the 12M-param model to 2–3M (~5MB ONNX). 20–50 DDIM steps. Target: < 10s on WebGPU, < 30s on WASM fallback.

## M11 — Latent diffusion (VQ-VAE)

Compress spectrograms via VQ-VAE (128×352 → 32×88 latent), run diffusion in latent space. 16× fewer pixels per step. Same approach as Stable Diffusion / AudioLDM.

## Optimisations backlog

- **HiFi-GAN vocoder:** replace Griffin-Lim to remove metallic timbre artefacts
- **Data scaling:** use full unbalanced 15k loop set with LR scheduling / early stopping
- **Model distillation:** 12M → 2–3M params for browser delivery

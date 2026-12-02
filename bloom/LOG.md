# Session Log

## Session 3 — Phase 2 Training + Evaluation (2026-12-02)

Branch: `feature/phase-2-domain-translation`

### Highlights

- CycleGAN trained 40 epochs overnight (~25hrs on M3 MPS, 18k spectrograms)
- Timbral shift audible in both directions (SID↔MOD), structure well preserved, subtle due to close domains
- Diminishing returns after epoch ~20 — later epochs refine texture, not structure
- Generated formal 8-sample set + HTML comparison page
- Fixed `generate_samples.py` PosixPath safe-globals for PyTorch 2.6+
- Findings documented in `docs/cyclegan-findings.md`
- Phase 2 complete; Stage 1 two-thirds done

## Session 2 — Phase 2: Domain Translation (2026-12-01)

Branch: `feature/phase-2-domain-translation`

### Highlights

- CycleGAN — ResNet generators (9 residual blocks), PatchGAN discriminators (70x70), cycle consistency + identity loss, replay buffer, linear LR decay. 18 tests.
- Pix2pix — U-Net generator (7-level encoder-decoder with skip connections), PatchGAN discriminator (concatenated input+output), L1 reconstruction loss (λ=100). 16 tests.
- Paired data loader (`bloom/data/paired.py`) — matches stems across chip dirs, documents how to create paired data (drift has no shared stems currently)
- Spectrogram visualisation (`bloom/viz/spectrograms.py`) — side-by-side plots, numpy/tensor input handling. 12 tests.
- Sample generation pipeline — `scripts/generate_samples.py` loads any model type, generates spectrograms, reconstructs audio via Griffin-Lim
- Model comparison tool — `scripts/compare_models.py` produces self-contained HTML with embedded spectrograms and audio players
- CycleGAN and pix2pix config schemas added to Pydantic config
- Chunked training scripts for both models (checkpoint resume, sample generation, audio playback)
- Code review: fixed dead code, wrong return type, MPS inconsistency, misplaced import, no-op type alias
- Explainers: CycleGAN, pix2pix, U-Net, ResNet generator, PatchGAN, replay buffer
- 92 tests total, mypy clean across 17 source files

### Not completed

- B2 (listening evaluation) — requires training the models first, deferred to between-sessions

## Session 1 — Phase 1: Data Pipeline + GAN Fundamentals (2026-12-01)

Branch: `feature/phase-1-data-pipeline-gan-fundamentals`

### Highlights

- Imported drift's mel-spectrogram pipeline — dataset class with chip-type filtering, Griffin-Lim vocoder, 16 tests
- Created data scripts — download (SID + MOD), build spectrograms (render → slice → mel-spec), verify stats
- Built vanilla GAN — Generator (ConvTranspose2d × 5), Discriminator (Conv2d × 5 + spectral norm), BCE loss, MPS support, chunked training script
- Built WGAN-GP — Critic (GroupNorm, no sigmoid), gradient penalty (λ=10), Wasserstein loss, 5:1 critic ratio, Adam β=(0.0, 0.9)
- Pydantic v2 config schema for training params
- 46 tests, mypy clean across 12 source files
- Code review: fixed duplicate import in spectrograms.py, replaced deprecated `only_inputs=True` in gradient penalty
- Explainers: mel spectrograms, Griffin-Lim, GANs, WGAN-GP

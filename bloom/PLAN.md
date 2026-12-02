# Bloom — Roadmap

Two stages: audio GANs first (learn the fundamentals in a forgiving domain), then tabular GANs (build the intuition needed for synthetic data work later).

Data: drift provides 54k chiptune spectrogram segments across 4 chip types (SID, AY, MOD/XM, VGM), plus the full mel-spec pipeline and Griffin-Lim vocoder. Prism provides 159-dim analysis labels for conditioning and tabular experiments.

## Stage 1: Audio GANs

### Phase 1: Data Pipeline + GAN Fundamentals ✓ (Session 1)

### Phase 2: Domain Translation ✓ (Sessions 2–3)

- [x] CycleGAN — unpaired chip-type translation (SID ↔ MOD), 40 epochs, ~25hrs on M3
- [x] Cycle consistency loss — understand why it works (and when it doesn't)
- [x] pix2pix — paired translation architecture built; skipped training (no shared stems for paired data)
- [x] Compare: CycleGAN vs pix2pix — CycleGAN was the right choice; pix2pix needs paired data we don't have
- [x] Audio reconstruction — Griffin-Lim from generated spectrograms (reuse drift's vocoder)
- [x] Listening tests — timbral shift audible in both directions, structure preserved, subtle due to close domains
- [x] Findings documented in `docs/cyclegan-findings.md`

### Phase 3: Conditional Generation

- [ ] Conditional GAN (cGAN) — generator takes a chip type or style label as input
- [ ] Use melody analysis labels (from Prism sibling project) as conditions
- [ ] Evaluate: does conditioning improve output quality and relevance?
- [ ] Compare: unconditional vs conditional generation on same data

## Stage 2: Tabular GANs

### Phase 4: Tabular GAN Fundamentals

- [ ] CTGAN on a simple tabular dataset (melody labels from sibling project, or a public dataset like Adult/Census)
- [ ] Mode-specific normalisation — how CTGAN handles multi-modal continuous distributions
- [ ] Conditional vector — how CTGAN balances categorical column sampling
- [ ] Mixed-type handling — categoricals (mood, genre) + continuous (tempo, energy score) in one model
- [ ] Compare: raw GAN output vs CTGAN on tabular data quality

### Phase 5: Advanced Tabular Synthesis

- [ ] CTAB-GAN — adds classifier and information loss to improve column correlations
- [ ] VAE-GAN hybrid (T-VAE-GAN) — combine VAE techniques (from Prism) with GAN discriminator
- [ ] Compare architectures: CTGAN vs CTAB-GAN vs T-VAE-GAN on same dataset
- [ ] Evaluation metrics:
  - [ ] Statistical similarity — column distributions, correlations, pairwise relationships
  - [ ] ML utility — train classifier on synthetic, test on real (and vice versa)
  - [ ] Privacy — membership inference attack, nearest-neighbour distance to real records
  - [ ] Edge case coverage — does the model generate rare but valid combinations?

### Phase 6: Demo — Hear the Difference

The deliverable. Side-by-side audio comparisons showing what each architecture learned.

- [ ] Audio sample page (HTML, like drift/chant) with before/after pairs:
  - [ ] Vanilla GAN — generated spectrograms → audio (does it sound like anything?)
  - [ ] WGAN-GP — same, compare stability improvement
  - [ ] CycleGAN — SID input → MOD output, and reverse
  - [ ] pix2pix — paired translation (if built)
  - [ ] cGAN — conditioned generation samples
- [ ] Tabular results section — real vs synthetic data, evaluation metrics per architecture (CTGAN, CTAB-GAN, T-VAE-GAN)
- [ ] Short write-up per architecture: what it did well, where it failed, what surprised us

The explainers written along the way and the working code are what inform future work — Phase 6 just makes the results audible and comparable.

## Data Augmentation Ideas (Audio)

- Pitch shift spectrograms (transpose)
- Time stretch (tempo change without pitch change)
- Random cropping of spectrogram segments
- Noise injection at varying levels

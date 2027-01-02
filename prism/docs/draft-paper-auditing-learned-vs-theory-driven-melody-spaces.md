> **Working Draft (For Collaborator Review)** — This document is a preliminary paper outline shared for discussion and co-authoring feedback, not a finished manuscript or submission to *Journal of New Music Research*. Metric choices, baselines, and scope are intentionally open to revision.
>
> - **Project & Demo:** [Prism Live Demo](https://benwaar.github.io/music/prism/) · Repo links: `PLAN.md`, `LOG.md`, `explainers/`
> - **Status:** Phase 8 engineering complete (255 tests, strict typing, ONNX WASM export, agentic/MCP harness); quantitative alignment experiments and leakage-free split audit are pending.
> - **Feedback requested:** Does this diagnostic framing fit JNMR? Which alignment metrics/baselines should be locked before running multi-seed ablations, and would you be interested in co-authoring (including a potential Paper 2 listener study)?

# Auditing Learned vs. Theory-Driven Melody Spaces: A Diagnostic Study of Prism on Lakh MIDI

## Abstract

Small symbolic-music corpora are widely used to prototype latent-space models for cross-modal and affective applications, including chromesthesia-inspired audio-to-colour mapping, yet their representational geometry is rarely audited against music-theory descriptors before perceptual testing. We present a diagnostic study of **Prism**, a compact gated recurrent unit variational autoencoder (GRU-VAE) trained on 956 melodies from the Lakh MIDI Dataset and evaluated against theory-grounded descriptors from `melody-features`. Comparing source-grouped splits against naive post-augmentation splits, we measure how transposition and tempo scaling—alongside Kullback–Leibler regularisation—alter reconstruction fidelity, clustering, and representational alignment across seeds. Rather than claiming perceptual validity without listeners, we identify where learned embeddings and music-theory features agree, where augmentation inflates apparent similarity, and which high-disagreement melodies provide a principled stimulus set for future human chromesthesia studies.

## Section Outline

### 1. Introduction
- Motivation: why researchers inspecting cross-modal or synaesthesia-inspired melody spaces need a pre-perceptual geometry check.
- Scope: compact GRU-VAE + `melody-features` on 956 Lakh MIDI melodies; explicitly frames agentic/MCP orchestration and browser ONNX deployment as supporting engineering rather than the paper's core claim.
- Contribution: a leakage-free diagnostic baseline and a disagreement-driven stimulus-selection method for future *Journal of New Music Research* (JNMR) perception work.

### 2. Corpus, Feature Representation, and Split Protocol
- Lakh MIDI melody subset (956 source tracks) and music-theory-grounded metadata (`melody-features`).
- Leakage-free grouping by source melody ID prior to transposition and tempo scaling (contrasted with post-augmentation splitting).
- Summary table of corpus counts, augmentation factors, and held-out evaluation rules.

### 3. Model and Diagnostic Methodology
- GRU-VAE architecture, reconstruction/KL objective, and baseline projections (`melody-features` PCA/UMAP, unregularised or reference autoencoder).
- Alignment metrics: representational similarity (e.g., linear CKA or RSA), retrieval/neighbourhood overlap, and multi-seed variance.
- Disagreement mining: ranking melodies with the largest gap between latent proximity and theory-feature similarity.

### 4. Experiments: Augmentation, Regularisation, and Leakage
- Leakage audit: score inflation when augmented siblings cross train/validation/test boundaries.
- Ablations: transposition only, tempo scaling only, combined augmentation, and KL weighting across fixed seeds.
- Browser parity note (brief): numerical drift check between PyTorch and exported ONNX WebAssembly inference used for visual inspection.

### 5. Musical Analysis and Disagreement Cases
- Qualitative inspection of melodies where `melody-features` and VAE latents converge (e.g., contour/register) versus diverge (e.g., phrasing, metric ambiguity, MIDI/label noise).
- Why `t-SNE` plots alone misread small corpora and how proxy labels skew apparent clusters.

### 6. Limitations, Ethics/Declarations, and Future Study Path
- No human chromesthesia ratings yet; no claim of biological synaesthesia.
- Concrete handoff to Paper 2: using the high- and low-disagreement melodies as controlled stimuli for a listener colour-rating study, plus data/code availability and AI-usage disclosures.
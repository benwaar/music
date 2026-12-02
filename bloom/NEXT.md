# Next Session — Phase 3: Conditional Generation

## Context

Stage 1 audio GANs: Phases 1–2 complete. CycleGAN trained, findings documented. This is the final audio phase before tabular GANs (Stage 2).

## Phase 3 tasks

- [ ] cGAN architecture — generator takes chip-type label as conditioning input
- [ ] Conditioning approach — concatenate one-hot label to noise vector, or use conditional batch norm
- [ ] Train cGAN on SID+MOD segments with chip-type labels
- [ ] Evaluate: does conditioning improve output quality vs unconditional (vanilla GAN)?
- [ ] Stretch: condition on Prism's melody analysis labels (mood, energy, style)
- [ ] Generate comparison samples (unconditional vs conditional)
- [ ] Update HTML comparison page with cGAN results
- [ ] Document findings
- [ ] Explainers: conditional GANs, class-conditional generation, projection discriminator

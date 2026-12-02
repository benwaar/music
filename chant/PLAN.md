## Plan

### M1 — Dataset: text-to-note-table pairs ✓

Parsed drift's chip-tune archive into 2,684 text-caption + note-table pairs across 5 formats (SID, AY, MOD, XM, VGM).

### M2 — LoRA adapter for text-conditioned sequence generation ✓

SmolLM2-360M base, 671-token vocabulary, LoRA rank 8 (819K params, 0.23%). CPU-only training in ~35 minutes. 92.4% quality gate after post-generation fixes.

### M3 — Evaluation pipeline ✓

Batch evaluation, musical coherence metrics, conditioned-vs-unconditioned comparison. MIDI render pipeline via Rust `chant-host` binary (eno-state-zx crate). Three rounds of quality improvement: 68.2% → 80.3% → 92.4%.

### M4 — Playback and demo ✓

End-to-end: `python -m chant.render "prompt" -o out.wav`. LoRA adapter committed to repo (6.5MB). Works on fresh clone after `setup.sh`.

## Archive readiness

- [x] Bundle LoRA adapter — committed to `models/lora_adapter/`
- [x] Base model dependency — `setup.sh` downloads SmolLM2-360M from HuggingFace
- [ ] Verify cold-clone workflow (untested — left for when repo moves to music)
- [ ] Fix utala (games repo) retraining (separate project)

## Skills covered

| Skill | Detail |
|-------|--------|
| LoRA fine-tuning | Parameter-efficient adaptation of a pre-trained model |
| Custom tokenisation | Domain-specific vocabulary for structured sequences |
| Causal LM training | Prompt/completion pairs with label masking |
| Dataset curation | Building high-quality text-sequence pairs from existing data |
| Eval-driven training | Automated evaluation pipeline, not just loss curves |
| Multimodal | Text → structured sequence generation (same shape as text → event series) |

## Base model

**SmolLM2-360M** — chosen for CPU trainability and fast iteration. 362M parameters, Llama architecture, 8192 token context window, 49K BPE vocabulary. LoRA adapters bring the trainable surface down to 819K parameters (0.23%), making a full training run feasible on a laptop CPU in minutes.

## References

| Resource | What it covers |
|----------|---------------|
| [Llama-3.2-1B-Chiptune-MIDI](https://huggingface.co/omayib/Llama-3.2-1B-Chiptune-MIDI) | LoRA fine-tune of Llama 3.2 1B on chiptune MIDI. Closest prior art — same concept, no eval pipeline or playback loop. |
| [MIDI-LLM](https://arxiv.org/abs/2511.03942) | Extends Llama 3.2 1B with MIDI tokens for text-to-MIDI. Two-stage training recipe. ISMIR 2026 paper. |
| [Text2Music-InstrumentControl](https://github.com/sooyoung-ryu/Text2Music-InstrumentControl) | LoRA fine-tuning for instrument-level control in text-to-music generation. |
| [MusicGen LoRA](https://github.com/ylacombe/musicgen-dreamboothing) | Practical guide to fine-tuning MusicGen with LoRA. |
| [ACE-Step LoRA experiments](https://www.tavus.io/blog/learnings-from-random-lora-finetuning-experiments-on-a-guided-music-synthesis-diffusion-model) | What breaks when you LoRA a music diffusion model. Practical lessons on attention and text processing. |

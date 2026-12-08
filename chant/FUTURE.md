# Future — Chant

Ideas and loose ends for a future session. Not planned, not prioritised.

## Expansion ideas

- **Larger base model:** SmolLM2-360M was chosen for CPU trainability. A larger model (1B+) with GPU training could improve musical coherence beyond the 92.4% quality gate
- **Multi-instrument conditioning:** current output is single-channel note tables. Multi-channel generation would produce fuller arrangements
- **Browser demo:** export LoRA-adapted model to ONNX, generate note sequences in-browser (similar to prism/signal-hunt pattern)
- **Real-time generation:** stream tokens as they're generated, render incrementally via Web Audio

## References

| Resource | What it covers |
|----------|---------------|
| [Llama-3.2-1B-Chiptune-MIDI](https://huggingface.co/omayib/Llama-3.2-1B-Chiptune-MIDI) | LoRA fine-tune of Llama 3.2 1B on chiptune MIDI. Closest prior art. |
| [MIDI-LLM](https://arxiv.org/abs/2511.03942) | Extends Llama 3.2 1B with MIDI tokens for text-to-MIDI. ISMIR 2026. |
| [Text2Music-InstrumentControl](https://github.com/sooyoung-ryu/Text2Music-InstrumentControl) | LoRA for instrument-level control in text-to-music generation. |
| [MusicGen LoRA](https://github.com/ylacombe/musicgen-dreamboothing) | Practical guide to fine-tuning MusicGen with LoRA. |
| [ACE-Step LoRA experiments](https://www.tavus.io/blog/learnings-from-random-lora-finetuning-experiments-on-a-guided-music-synthesis-diffusion-model) | What breaks when you LoRA a music diffusion model. |

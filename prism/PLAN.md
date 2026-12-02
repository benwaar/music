# Prism — Roadmap

ML PoC first — prove the pipeline works end-to-end before investing in agentic tooling.

## Track 1: ML PoC (Phases 1–5)

### Phase 1: Data Pipeline + Pydantic Schemas ✓

**Checkpoint: typed, validated data pipeline with test coverage?** ✓

Done — see LOG.md Session 2.

### Phase 2: Melody VAE ✓

**Checkpoint: VAE trains and loss decreases on melody data?** ✓

Done — see LOG.md Session 4.

### Phase 3: Data Quality + Real Data Import ✓

**Checkpoint: real-world data with music-theory-grounded labels?** ✓

Done — this session. Dropped synthetic corpus, imported 956 real Lakh MIDI files, grounded validator in melody-features (Whyatt & Harrison 2026), auto-labelled corpus.

### Phase 4: Retrain VAE + Latent Space Validation ✓

**Checkpoint: does the VAE learn meaningful structure from real data?** ✓

Done — see LOG.md Session 6. Latent space shows 5–7 clusters by mood/energy. Interpolation smooth, generation above corpus average. Milestone: proceed to cross-modal head.

### Phase 5: Cross-Modal Head ✓

**Checkpoint: can we map melody → visual parameters?** ✓

Done — see LOG.md Session 7. Brightness r=0.71 (strongest), saturation/motion moderate. Hue directionally correct. PoC milestone: end-to-end pipeline works.

---

## Track 2: Agentic (Phases 6–9)

Only start once Track 1 PoC proves out. **PoC passed — Track 1 complete.**

### Phase 6: PydanticAI Agent Enhancements

We already have a basic PydanticAI experiment agent (Phase 2). Enhance it now that the ML pipeline is proven.

- [ ] Experiment logging — serialise results to JSON after each run
- [ ] Agent decides hyperparams based on past results
- [ ] Multi-provider tested end-to-end (Ollama + Claude gateway)

### Phase 7: Strands Agent + Pipeline Automation

- [ ] Strands agent wrapping the end-to-end pipeline (data → VAE → cross-modal → visual)
- [ ] Tool definitions for each pipeline step
- [ ] Agent decides what to run next based on results (model-driven, not scripted)
- [ ] Observability: OpenTelemetry traces of agent decisions and tool calls

### Phase 8: FastMCP Server + RAG Memory

**MCP:** Expose the full ML pipeline as a FastMCP server.

- [ ] FastMCP server with decorator-based tool registration
- [ ] Tools: `load_data`, `train_vae`, `evaluate`, `visualise`, `cross_modal_map`, `generate_melody`, `interpolate`
- [ ] Resources: expose melody corpus, experiment history, latent space plots as MCP resources
- [ ] Transports: stdio for Claude Code integration, HTTP for remote access

**RAG:** Agent memory via retrieval — plain Python first, then LightRAG.

- [ ] Plain Python RAG: sentence-transformers embeddings + vector search over experiment history
- [ ] LightRAG: knowledge-graph layer over experiment history
- [ ] Memory: avoid repeating failed experiments, suggest next steps based on retrieved context

### Phase 9: Personalised Cross-Modal + Reverse Direction

**The chromesthesia loop — learn the user's colour-sound mapping, then use it both ways.**

**Calibration UI:**
- [ ] Play a melody, show 4–5 Rothko palette variants for the same song
- [ ] User picks the one that "feels right" — repeat for ~10 songs
- [ ] Learn per-user colour-emotion mapping (affine transform on visual params, or fine-tune cross-modal head)

**Adapted model:**
- [ ] Per-user palette preferences stored as a lightweight transform
- [ ] "Their melancholic" might be deep blue where someone else's is grey-purple — both valid
- [ ] Neurodivergent/chromesthesia-friendly: no "correct" mapping, system adapts to the user

**Reverse direction (image → melody):**
- [ ] Inverse cross-modal head: visual params → latent vector
- [ ] Extract band colours, proportions, edge softness from a Rothko image → visual params
- [ ] Full loop: user paints/picks a Rothko → visual params → inverse head → latent → VAE decoder → melody
- [ ] The melody reflects *their* learned palette, not a generic one

**Interactive exploration:**
- [ ] Interactive latent space explorer (plotly or streamlit)
- [ ] PydanticAI agents as MCP clients connecting to the FastMCP server
- [ ] Specialised agents: data agent, training agent, analysis agent, orchestrator

---

### Phase 10: Ship to Browser — Model Export and Inference Comparison

**Checkpoint: can we run the full pipeline client-side in a browser?**

The inference pipeline (encoder + cross-modal head) is 63K params / ~472 KB. Small enough to run entirely client-side. Export, benchmark, and ship.

**Export to two formats:**
- [ ] **ONNX Runtime Web** — PyTorch → ONNX export, run on WebAssembly
- [ ] **TensorFlow.js** — ONNX → TF conversion, runs on WebGL (GPU accelerated)

**Benchmark:**
- [ ] Inference latency per melody (cold start + warm)
- [ ] Bundle size (model weights + runtime)
- [ ] Mobile performance (throttled CPU, low-end device emulation)
- [ ] Comparison table: ONNX vs TF.js — latency, size, maintainability

**Ship:**
- [ ] Static web page — pick a melody, see its Rothko in real time
- [ ] No server, no API calls, fully offline-capable
- [ ] Melody corpus bundled as JSON (or let users paste/upload their own)

**Milestone:** Prism runs in a browser tab. The model is the size of two web fonts.

---

## Lessons (ongoing)

Captured as explainers, not a build phase. Written at end of each session.

- [ ] What each framework is for: PydanticAI (typed I/O), Strands (agent loop), FastMCP (protocol server), LightRAG (graph retrieval)
- [ ] MCP patterns, memory patterns, multi-agent patterns that transfer
- [ ] What didn't work

## Refinements (post-PoC)

Improvements to revisit once the end-to-end pipeline works.

- [ ] **Human-annotated emotion labels** — replace auto-derived labels with Emotion4MIDI probabilities. Better supervision for the cross-modal head
- [ ] **Larger corpus** — 17k files available from the Lakh GitHub mirror, currently using 1k
- [ ] **Multi-track MIDI** — currently extracting monophonic melody line only
- [ ] **Auto-label calibration** — tune thresholds (rhythm 100% "steady" and character 96% "structured" suggest the bins are too coarse)
- [ ] **Music theory validator calibration** — tune overall_score weights against human judgement

# LOG — Session History

## Session 7 — Phase 5: Cross-Modal Head (2026-11-30)

Mapped melody latent vectors to visual parameters. **Milestone: PoC end-to-end — melody in, visual params out.**

1. **VisualParams schema** — 5-dim visual space: hue (0–360), saturation, brightness, motion, texture (all 0–1). CrossModalConfig for training. 15 schema tests
2. **CrossModalHead** — MLP (32→64→32→5) with sigmoid activations. Proxy target derivation from melody labels (mood→hue, energy→saturation, octave→brightness, movement→motion, rhythm/character→texture). 24 tests
3. **Training** — 956 melodies encoded via frozen VAE encoder, trained 100 epochs. Loss 0.048→0.023 (normalised [0,1] scale)
4. **Evaluation** — brightness strongest correlation (r=0.71, R²=0.50), saturation and motion moderate (r≈0.22–0.26), hue and texture weak. Directionally correct: bright melodies → warmer hue than melancholic
5. **Code review fixes** — normalised hue to [0,1] in MSE loss (was dominating at 360× scale), added `map_location="cpu"` to all torch.load calls
6. **Plots** — mood vs hue scatter, energy vs saturation scatter, 15-melody colour swatches
7. **Explainers** — 3 written (cross-modal learning, proxy targets/surrogate supervision, frozen encoder pattern)
8. **Gate** — 190 tests green, mypy clean

## Session 6 — Phase 4: Retrain VAE + Latent Space Validation (2026-11-30)

Trained VAE on real data, validated latent space structure. **Milestone passed — proceed to cross-modal head.**

1. **VAE retrained** — 956 melodies augmented to 3,824 (transpose + tempo scale). Loss 766→364, KL 5.99→2.75 (no posterior collapse). Checkpoint at `_data/checkpoints/vae_latest.pt`
2. **Latent space clusters visible** — t-SNE shows 5–7 distinct islands. Mood (bright/melancholic) and energy (low/medium) show clearest binary separation. Movement shows partial 3-way split. Tempo forms a smooth gradient
3. **Generation quality** — 20 random samples decoded from N(0,1). Average score 0.698 vs corpus average 0.656 — generated melodies score above real ones on music theory validation
4. **Interpolation smooth** — 3 contrasting pairs (bright↔dark, high↔low energy, random). All transitions smooth, minimum cosine similarity 0.927. No mid-point collapse
5. **Reconstruction low** — pitch accuracy 3.1%, duration 17.6%, MSE 426. Expected with kl_weight=1.0 (prioritises structured latent space over faithful reconstruction)
6. **Code review fixes** — removed unused type-ignore on sklearn import, added mkdir for checkpoint/reports dirs
7. **Explainers** — 5 written (prism-vision concept doc, training loop, checkpointing, generative evaluation, t-SNE in practice)
8. **README rewritten** — leads with the concept (LLMs do this, we're learning how), links to prism-vision explainer
9. **Gate** — 151 tests green, mypy clean

## Session 5 — Phase 3: Data Quality + Real Data Import (2026-11-30)

Validated data quality, dropped synthetic corpus, switched to real music.

1. **Music theory validator** — built custom checks, then rewrote using melody-features library (Whyatt & Harrison 2026, Cambridge). Grounded in FANTASTIC, jSymbolic, IDyOM toolboxes
2. **Real data import** — 1,000 Lakh Clean MIDI files downloaded from GitHub mirror, 956 successfully converted to our JSON schema via pretty_midi
3. **Data quality comparison** — synthetic scored 0.84, real scored 0.79. Synthetic was *too clean* — algorithmically generated, not real music. Dropped synthetic corpus
4. **Auto-labelling** — derived mood/energy/movement/character/imagery/rhythm from melody-features analysis (key, mode, tonal clarity, stepwise motion, pitch range, rhythm variability)
5. **MIDI playback** — melody_to_midi + render_audio for ear-checking
6. **Corpus decision** — train on real Lakh data only. Synthetic kept as test fixtures only
7. **Plan restructured** — ML PoC first (Phases 1–5), agentic after (Phases 6–9). Checkpoints at latent space validation and cross-modal mapping
8. **Skill fix** — `/study next` stops exploring before spawning agents, `run.sh` updated
9. **Gate** — 151 tests green, mypy clean, 24 source files

## Session 4 — Phase 2: Melody VAE + PydanticAI Agent (2026-11-30)

Full Phase 2 implementation. All five agents' work complete + code review fixes.

1. **VAE** — GRU-based encoder/decoder with reparameterisation trick. MelodyVAE with ELBO loss (MSE recon + weighted KL). 6 tests
2. **Training loop** — `train_epoch` + `train` functions. Loss decreases over epochs. ExperimentResult tracks best epoch. 5 tests
3. **Data augmentation** — transpose (MIDI arithmetic, C3–B6 clamp), tempo_scale (duration × factor, tempo inversely), seeded augment_dataset. 15 tests
4. **Latent space viz** — encode_corpus (mu vectors), plot_latent_2d (t-SNE scatter), interpolate (lerp + decode). 8 tests
5. **PydanticAI agent** — multi-provider (Ollama/Claude/GLM), TrainingRequest structured output, fallback regex extraction, 4 tool functions. 14 tests
6. **Code review fixes** — t-SNE float32 cast, optimizer type widened, empty dataset guard, PRISM_DATA_DIR env var, ProviderConfig → BaseModel, namespace cleanup, test assertion narrowed
7. **Explainers** — 5 written (VAE, GRU, latent space, data augmentation, PydanticAI)
8. **Skill fix** — `/study next` now skips exploratory reads, spawns agents immediately. End-of-session prompts for setup instead of auto-running
9. **Gate** — 75 tests green, mypy clean across 20 source files

## Session 3 — Code Review + Planning (2026-11-30)

Review, fixes, and roadmap restructuring. No new ML code.

1. **Code review** — found critical vocab drift in label encoder (style/imagery/mood terms silently dropped). Rebuilt LABEL_VOCAB from corpus (159 dims, avg 8.6 non-zero bits per melody)
2. **Minor fixes** — `logging.warning` → `logger.warning`, relative path in test_dataset, double JSON parse in validate_corpus
3. **Framework strategy** — settled on PydanticAI (typed agents), Strands (agent loop), FastMCP (MCP server), LightRAG (graph RAG). Each teaches a distinct layer
4. **RAG strategy** — plain Python vector search first, then LightRAG knowledge-graph layer
5. **Plan restructured** — broke 5 phases into 7: smaller phases, cleaner progression, no dependency gaps
6. **Explainers** — 3 written (schemas, tensor encoding, dataset), added to /study skill as end-of-session step
7. **Tooling** — `run.sh` venv wrapper, `.env`/`.env.example` for multi-provider config, `.claude/settings.json`

## Session 2 — Phase 1: Data Pipeline + Pydantic Schemas (2026-11-30)

Full Phase 1 implementation. All four agents' work complete.

1. **Pydantic schemas** — `Note`, `Analysis`, `Melody`, `DataConfig`, `TrainingConfig`, `EvalMetrics`, `ExperimentResult` with validation (pitch range, tempo bounds, non-empty analysis)
2. **Data loader + encoder** — load melody JSONs, encode pitch→MIDI int + duration float as tensors, multi-hot label encoding for analysis dimensions
3. **Melody corpus** — 59 algorithmically generated melodies covering all 7 analysis dimensions (mood, style, energy, movement, character, imagery, rhythm)
4. **PyTorch Dataset** — `MelodyDataset` with pad/truncate, reproducible train/val split
5. **Gate checks** — 27 tests green, mypy clean, corpus validates

## Session 1 — Project Setup + Phase 1 Planning (2026-11-30)

Setup and planning session. No ML code yet — scaffolding and design only.

1. Initial repo with README, CLAUDE.md, PLAN.md
2. Imported inspiration docs from eno project (chromesthesia, Rothko, aura-mood-dsl, gen-music-history)
3. Imported img2song/melody2lyrics prompts from eno
4. Stripped melody data to schema + 2 examples (sunbeam.json, test-mood-melancholy.json)
5. Added pyenv (.python-version), venv setup script, pyproject.toml, requirements.txt
6. Created empty package scaffolding: `prism/{data,models,schemas,viz}/__init__.py`
7. Created `/study` skill with NEXT.md → LOG.md session loop
8. Designed Phase 1 (NEXT.md) with 4-agent plan: schemas, data loader, melody generation, wiring

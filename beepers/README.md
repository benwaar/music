# Eno State ZX

[![crates.io](https://img.shields.io/crates/v/eno-state-zx.svg)](https://crates.io/crates/eno-state-zx)

A 1-bit ZX Spectrum beeper synth. Four engines built from Z80 assembly first principles, then ported to Rust as a VST3/CLAP plugin.

Same algorithms, same tone tables, same sound — the integer T-state simulation matches the real hardware.

## Engines

| # | Engine | What it does |
|---|--------|-------------|
| 1 | Tone | 1ch + 2ch interleave, detuned unison |
| 2 | Pulse Width | Duty cycle, fake volume, timbre control |
| 3 | Noise & SFX | PRNG percussion, pitch sweeps |
| 4 | Synthesis | Envelopes, vibrato, accent, tone+noise mix |

## Install

As a Rust library:

```bash
cargo add eno-state-zx
```

For `no_std` (WASM / embedded):

```bash
cargo add eno-state-zx --no-default-features
```

## Quick start

```bash
./setup.sh                    # install deps (pasmo, Rust, Python venv)
source .venv/bin/activate     # activate Python env

# Z80 assembly
cd zx && ./play.sh 1.1       # build + play in Fuse emulator

# Rust CLI
cd eno-state && cargo test    # 42 tests
cargo run -- --demo           # render D major scale to WAV

# VST3/CLAP plugin
cd eno-state && cargo xtask bundle eno-state-zx-plugin
# → target/bundled/eno-state-zx-plugin.vst3
# → target/bundled/eno-state-zx-plugin.clap

# Headless test
./tools/test_plugin.py        # loads plugin, sends MIDI, renders WAV → PASS
```

## Architecture

Two Rust crates in the `eno-state/` workspace:

- **`eno-state-zx`** — publishable library on [crates.io](https://crates.io/crates/eno-state-zx). DSP engines only, `no_std`-compatible. The `alloc` feature gates bulk-render functions that use `Vec`.
- **`eno-state-zx-plugin`** — local plugin wrapper. Depends on the library + nih-plug. Builds VST3/CLAP bundles. Not published.

Each engine is a standalone module. The plugin composes them.

## For learners

The Z80 exercises in `zx/` build each engine step by step — from a bare speaker toggle to a multi-channel synth. Reference engines in `zx/reference/` are the answer key.

- [LEARN-ASM.md](docs/LEARN-ASM.md) — Z80 assembly quick reference
- [LEARN-AUDIO.md](explainers/LEARN-AUDIO.md) — audio and sound design concepts
- [LEARN-RUST.md](docs/LEARN-RUST.md) — Rust quick reference
- [COMPARE-ENGINES.md](docs/COMPARE-ENGINES.md) — Z80 vs Rust with spectrogram proof

## Knowledge corpus

The `knowledge/` directory contains a searchable corpus of Z80/Spectrum reference material (instructions, ROM routines, beeper engine techniques). Run `knowledge/setup.sh` to fetch sources, normalise chunks, and build the FAISS index. The MCP server for Claude sessions lives in the shared `agenticai/knowledge-mcp/` repo.

## Part of Eno State

Eno State ZX is the first in a series of synth plugins faithfully emulating classic chip sound generation. Each chip gets its own engine library; the **Eno State** brand ties them together.

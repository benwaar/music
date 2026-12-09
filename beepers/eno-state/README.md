# Eno State ZX

1-bit ZX Spectrum beeper synth engines in Rust. Faithful integer T-state simulation — same algorithms, same tone tables, same sound as the real Z80 hardware.

[![crates.io](https://img.shields.io/crates/v/eno-state-zx.svg)](https://crates.io/crates/eno-state-zx)

## Install

```bash
cargo add eno-state-zx
```

For `no_std` (WASM / embedded):

```bash
cargo add eno-state-zx --no-default-features
```

## Engines

| # | Engine | Rust module | Concept |
|---|--------|------------|---------|
| 1 | Oscillator | `tone_1ch`, `tone_2ch` | Period countdown, 2ch interleave |
| 2 | Pulse width | `tone_duty` | Asymmetric hi/lo periods for timbre |
| 3 | Noise & SFX | `noise` | PRNG percussion, pitch sweeps |
| 4 | Synthesis | `synthesis` | Envelopes, vibrato, accent, tone+noise mix |

## Quick start

```bash
cargo test              # 42 tests
cargo run -- --demo     # render D major scale to demo.wav
cargo run -- --danube   # render Blue Danube (2ch) to WAV
```

## How it works

The Z80 runs at 3.5 MHz. The Rust engine simulates the exact same integer countdown loop:

1. Each audio sample ~ 79.4 T-states (3,500,000 / 44,100)
2. Accumulate T-states, decrement the period counter per iteration
3. Toggle on zero, reload — same logic as the Z80
4. Output: -1.0 or +1.0 (square wave from 1-bit speaker)

All timing uses integer arithmetic — no floats in the DSP path.

## Plugin

Part of the **Eno State** synth collection. Available as:

- **VST3 / CLAP** — `Eno State: Beepers` (via [nih-plug](https://github.com/robbert-vdh/nih-plug))
- **openDAW WASM device** — `device-eno-state` (18KB, `abi::Instrument`)

The library is `no_std`-compatible — the `alloc` feature gates bulk-render functions that use `Vec`.

## Part of Eno State

First in a series of synth plugins faithfully emulating classic chip sound generation. Each chip gets its own engine library; the **Eno State** brand and [landing page](https://benwaar.github.io/music/eno-state) tie them together.

[Source & docs](https://github.com/benwaar/music)

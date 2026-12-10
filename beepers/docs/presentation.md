---
marp: true
theme: default
paginate: true
footer: github.com/benwaar/music — beepers
style: |
  section {
    font-family: 'Segoe UI', system-ui, sans-serif;
    word-wrap: break-word;
  }
  section p, section li {
    font-size: 0.88em;
    line-height: 1.45;
  }
  footer {
    font-size: 0.45em;
    opacity: 0.4;
  }
  section.title-slide {
    background: #1a1a2e;
    color: #fff;
  }
  section.title-slide h1 {
    font-size: 2.6em;
    margin-bottom: 0.1em;
    color: #fff !important;
  }
  section.title-slide p {
    color: rgba(255,255,255,0.7);
  }
  section.title-slide strong {
    color: #f97316;
  }
  section.title-slide a {
    color: rgba(255,255,255,0.5);
    font-size: 0.6em;
    text-decoration: none;
  }
  section:not(.title-slide) h2 {
    color: #1a1a2e;
    border-bottom: 2px solid #f97316;
    padding-bottom: 0.2em;
  }
  em {
    color: #555;
  }
  table {
    font-size: 0.85em;
  }
  table th {
    background: #1a1a2e;
    color: #fff;
  }
  code {
    background: #fef3e8;
    font-size: 0.85em;
  }
---

<!-- _class: title-slide -->
<!-- _paginate: false -->

![bg left:30% contain](logo.svg)

# Beepers

**1-bit sound synthesis from first principles**

The foundation layer — how sound works at the lowest level, and why it matters for everything above.

---

## What this is

A hands-on study of ZX Spectrum beeper engines. Four engines, built from scratch in Z80 assembly, each teaching a core synthesis concept.

No sound chip. No DAC (digital-to-analogue converter). One speaker bit. Toggle it fast enough and you get music.

| Engine | Concept | What you learn |
|--------|---------|---------------|
| **Oscillator** | Toggle at a rate | Frequency, period, pitch |
| **Pulse width** | Asymmetric toggle | Timbre, fake volume from 1 bit |
| **Noise & SFX** | Random toggle | Percussion, sweep, pitch bending |
| **Synthesis** | Combine techniques | Envelopes, vibrato, accent, mixing |

---

## Duty cycle — timbre from timing

A duty cycle is the ratio of "on" time to total cycle time. With one speaker bit, you can only be on or off — but *how long* you stay on before toggling off changes the sound completely.

- **50% duty** — on and off for equal time. A pure square wave. Hollow, buzzy tone.
- **25% duty** — on for a quarter, off for three quarters. Thinner, nasal — classic NES lead sound.
- **12.5% duty** — barely on at all. Sharp, reedy, almost like a plucked string.

The pitch stays the same (same total cycle length). Only the *shape* changes — and that shape is what gives a sound its character. Musicians call this **timbre**.

This is how a 1-bit speaker fakes volume and tonal variety. You can't change how loud the speaker is (it's either on or off), but you can change the proportion of on-vs-off within each cycle. A narrow pulse sounds quieter and thinner. A wide pulse sounds louder and fuller.

Every sound chip uses duty cycles — the Spectrum beeper just makes the mechanism obvious because there's nothing else to hide behind.

---

## Noise & sweep — breaking regularity

Engines 1 and 2 toggle the speaker at regular intervals — that gives you pitched tones. Engine 3 breaks the regularity to make percussion and effects.

**Noise drum** — a PRNG (pseudo-random number generator) drives the speaker. Random toggling = broadband noise = percussion. The "el cheapo" PRNG by Shiru (`ADD HL, DE; RLC H`) is fast, small, and sounds convincingly noisy. A pitch delay between toggles controls timbre: short delay = hi-hat hiss (1ms), medium = snare crack (2.6ms), long = kick thud (9ms).

**Sweep SFX** — same toggle loop as Engine 1, but `DEC C` shrinks the period each cycle. Shrinking period = rising pitch = laser (148ms). `INC C` instead = falling pitch = explosion (253ms). The starting period controls range; the decrement rate controls speed.

A pattern table drives the sequence: each 3-byte entry selects noise or sweep with its parameters. The combined demo plays hi-hat → snare → kick × 2, then a laser, then an explosion — all from one engine.

---

## Synthesis — shaping sound over time

Engines 1–3 produce raw waveforms. Engine 4 shapes them — the same inner loop, but what happens between outer steps changes.

**Envelope decay** — `INC E` after every 256 half-cycles. Period grows, pitch drops. A plucked string or bell character. 15 steps takes a note from 721 Hz down to 634 Hz — an audible arc.

**Vibrato** — alternating `ADD`/`SUB` on the period every N steps. The pitch wobbles around a centre. Speed controls how fast (steps per direction flip), depth controls how far (period units per step). `PUSH AF / POP AF` preserves the speaker state across the LFO math.

**Accent** — two toggle masks: `XOR 0x18` drives EAR+MIC (loud), `XOR 0x10` drives EAR only (quiet). Same frequency, different amplitude. A D major scale with alternating loud/quiet gives natural rhythmic emphasis — from one speaker bit.

---

## How it connects

Four related projects exploring sound from different angles.

```
Beepers              Signal Hunt           Chant                 Drift
───────              ───────────           ─────                 ─────
Build the signals    Classify them         Describe → generate   Generate from noise
```

- **Beepers** — learn what a waveform *is* by building one from a single bit
- **Signal Hunt** — given audio, classify notes and chords (CNN on Mel spectrograms)
- **Chant** — describe a tune in English, LLM generates note tables for beepers
- **Drift** — diffusion model creates new chip music from noise spectrograms

---

## The signal processing bridge

The same concepts appear across all four projects.

| Concept | Where it shows up |
|---------|-------------------|
| Frequency | Period counters, Mel spectrograms, diffusion y-axis |
| Harmonics | Duty cycle shape, CNN frequency bins, learned structure |
| Noise | PRNG toggle, classifier noise floor, diffusion schedule |
| Envelope | Amplitude shaping, volume contours, intensity over time |

You don't need ML to understand beepers. But understanding beepers makes the ML in the other three concrete — you know exactly what the models are learning to detect, describe, or generate.

---

## Also produces: a VSTi (virtual instrument plugin)

The same beeper engines, ported to Rust with faithful integer T-state simulation.

- Same algorithm, same tone tables, same frequencies — proven with spectrogram comparison
- No floats in the timing path — toggles at exact same T-state as the Z80
- Current: 1ch/2ch tone, duty-cycle timbre shaping, noise drum, sweep SFX
- Future: VST3/CLAP (audio plugin formats) via nih-plug, WASM (WebAssembly — runs in the browser at near-native speed) for openDAW

---

## Status

- Engine 1 complete — 1ch tone, 2ch interleave (Blue Danube), Rust port with integer T-state simulation
- Engine 2 complete — 1ch duty-cycle engine, timbre shaping (bass 65%, waltz accent 58%, neutral 50%), Rust port matched within 3ms
- Engine 3 complete — noise drum (PRNG burst, 0ms gap drift vs Z80) + sweep SFX (rising/falling pitch, 0.73ms max drift), Rust ports match
- Engine 4 complete — envelope decay (721→634 Hz arc), vibrato (232 Hz wobble), accent (loud/quiet D major scale), Rust ports match
- Spectrogram comparisons prove Z80 and Rust match for all completed engines

Learning docs, concept maps, and a `/learn` skill drive the exercises — each step introduces new Z80 concepts alongside the audio work.

*The hard part isn't the code. It's understanding what sound is when you only have one bit.*


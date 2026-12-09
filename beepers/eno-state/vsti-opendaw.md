# Running Raw Z80 Assembly in openDAW via WebAssembly

If you want openDAW to execute your actual `.asm` or `.bin` files directly in real time, compile a minimal Z80 emulator in C or Rust and run it inside a Web Audio `AudioWorklet`.

```text
+-------------------------------------------------------------+
|                      openDAW Studio                         |
|                                                             |
|   MIDI Notes ----> [ Z80 ASM AudioWorklet (Wasm) ]          |
|                           |                                 |
|                     Executes Z80 Code                       |
|                           |                                 |
|                  Reads OUT ($FE) state                      |
|                           |                                 |
|            Outputs 1-bit Audio Stream to DAW                |
+-------------------------------------------------------------+
```

## How the WebAssembly/AudioWorklet Pipeline Works

1. **Assemble your code:** Assemble your ZX Spectrum code into binary bytes with `pasmo` or `z80asm`.

2. **Calculate target cycle ticks:** The Z80 processor runs at approximately **3.25 MHz**. For every Web Audio sample (for example, at 44.1 kHz), run approximately **73 Z80 CPU cycles**:

   ```text
   3,250,000 / 44,100 ≈ 73.7 cycles per sample
   ```

3. **Capture port writes:** Intercept `OUT ($FE)` instructions from the Z80 assembly routines in the emulator loop.

## Authentic 1980s Beeper Emulation Tips

- **Bandlimited impulse train (BLEP):** Raw 1-bit square waves cause high-frequency aliasing at modern digital sample rates such as 44.1 kHz and 48 kHz. Applying a MinBLEP filter to state transitions (0 to 1 or 1 to 0) keeps the sharp 1980s chime without harsh aliasing.

- **Filter and speaker modeling:** The ZX Spectrum sound output passes through a basic low-pass filter and TV RF output. In Werkstatt, placing a one-pole low-pass filter around 4–6 kHz can produce an authentic retro warmth.

## Using the Chip Tune as an Instrument in openDAW

Instead of treating your chip tune player as a rigid background song file that plays from start to finish, you can turn it into a playable synthesizer instrument driven by openDAW's piano roll and shaped with modern effects.

### Signal Flow in openDAW

When you route your chip tune logic into an openDAW Werkstatt instrument, the signal flow looks like this:

```text
+------------------+     +------------------------+     +-------------------+     +------------------+
|   Piano Roll     | --> |   Z80 / Beeper DSP     | --> |   ADSR Envelope   | --> | Master Output    |
| (Note On / Off)  |     | (Generates 1-bit Wave) |     | (Shapes Volume)   |     | (openDAW Mixer)  |
+------------------+     +------------------------+     +-------------------+     +------------------+
```

1. **Piano roll (MIDI events):** When you draw notes in openDAW's piano roll, it sends `noteOn` events with pitch and velocity, plus `noteOff` events, to your custom TypeScript processor.

2. **Chip tune core:** Your ZX Spectrum-style routine or oscillator reads the incoming pitch, calculates the appropriate 1-bit square-wave frequency, and streams the raw retro sound.

3. **ADSR envelope:** Because a raw 1-bit beeper turns on and off instantly, causing harsh clicks, passing the signal through an attack, decay, sustain, and release (ADSR) envelope smooths the edges and can produce a synth lead, bass, or pad.

### TypeScript Werkstatt Processor

The following example shows MIDI note triggering and an envelope inside an openDAW `AudioWorklet` processor:

```typescript
class ChipSynthProcessor extends AudioWorkletProcessor {
  private frequency: number = 440;
  private gate: boolean = false;
  private envelopeLevel: number = 0;
  private sampleRate: number = 44100;

  // Handle MIDI messages from openDAW's piano roll
  constructor() {
    super();
    this.port.onmessage = (event) => {
      const { type, note, velocity } = event.data;
      if (type === 'noteOn') {
        this.frequency = 440 * Math.pow(2, (note - 69) / 12); // Convert MIDI note to frequency
        this.gate = true;
      } else if (type === 'noteOff') {
        this.gate = false;
      }
    };
  }

  process(inputs, outputs, parameters) {
    const output = outputs[0][0];

    for (let i = 0; i < output.length; i++) {
      // Simple Attack/Release envelope simulation
      if (this.gate) {
        this.envelopeLevel += 0.01; // Attack speed
        if (this.envelopeLevel > 1) this.envelopeLevel = 1;
      } else {
        this.envelopeLevel -= 0.005; // Release speed
        if (this.envelopeLevel < 0) this.envelopeLevel = 0;
      }

      // Generate retro 1-bit square wave phase
      // (Simplified representation of your chip routine)
      let sample = (Math.sin(this.phase) >= 0 ? 1 : -1);

      // Apply the ADSR envelope and output to openDAW
      output[i] = sample * this.envelopeLevel * 0.2; // 0.2 scales down the loudness
    }
    return true;
  }
}
```

### Additional Effects in openDAW

Once your chip sound is responding to the piano roll and running through an envelope, you can stack modern openDAW effects right on top of it:

- **Bitcrushers and distortion:** Crunch the retro sound further.
- **Modern reverbs and delays:** Give a small 1-bit ZX Spectrum beep a large, cinematic ambient space.
- **Filter sweeps:** Add a resonant low-pass filter to sweep the high frequencies of the 1-bit square wave.

## 48K Spectrum

One-bit beeper code is the ultimate form of bit-banging: manipulating hardware output pins through precise CPU cycle counting instead of relying on a dedicated audio chip.

Because the Z80 processor has no built-in audio DAC, the programmer must act as the audio clock:

- **The math:** Every Z80 instruction in the assembly loop takes a known number of T-states, or clock cycles.
- **The timing:** To play a specific frequency—for example, 440 Hz A—you must delay the CPU for an exact number of cycles between flipping the speaker bit high and low.
- **The trade-off:** While the music is playing, the CPU is fully occupied. It cannot process game physics, update the screen, or check the keyboard without risking unstable pitch or audio glitches.

### Bit-Banging in a Browser DAW

Bringing a true bit-banger routine into openDAW means that the Web Audio `AudioWorklet` is not merely calculating smooth mathematical sine waves. It is emulating each cycle-accurate CPU pause, output-state change, and register check at the audio sample rate.

When you route that raw, unfiltered bit-banger stream into openDAW's mixer, you get the buzzy, authentic 1980s crunch that a modern wavetable synth cannot easily reproduce.

---

## 128K Spectrum

The 48K machine forced the CPU to produce every raw tone through its bit-banging beeper. The 128K introduced a dedicated sound chip, the AY-3-8912, which functions as a programmable sound generator (PSG).

Instead of raw CPU loops, the 128K chip gave programmers dedicated hardware registers to control:

3 Independent Tone Channels (A, B, C): You could finally play true 3-note chords, harmonies, or independent lead, bass, and counter-melody lines simultaneously.

A White Noise Generator: Used for mixing in percussive sounds like snare hits, hi-hats, or sound effects (explosions, laser shots).

Hardware Envelopes: Instead of having to code software volume fades, the chip had built-in hardware envelope shapes (sawtooth, triangle, repeating decays) that automatically swept the volume of a channel.

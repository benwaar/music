/// Synthesis & Effects engines — Engine 4 of the Eno State ZX beeper synth.
///
/// Four effects built on top of the Engine 1 (1ch tone) core:
///   1. EnvelopeEngine  — INC/DEC period each Nth toggle (pitch decay/attack)
///   2. VibratoEngine   — LFO: ADD/SUB depth to period every Nth toggle
///   3. AccentEngine    — EAR+MIC (loud) vs EAR only (quiet) amplitude control
///   4. ToneNoiseMixEngine — interleave tone (period counter) with PRNG noise
///
/// All timing uses integer T-state arithmetic — no floats in the timing path.
/// Periods are 8-bit, matching Z80 register constraints.

const CPU_CLOCK: u64 = 3_500_000;
const T_PER_TICK: u64 = 24; // DEC D(4) + NOP(4) + NOP(4) + JR NZ taken(12)
/// Toggle path: last DEC D(4) + NOP(4) + NOP(4) + JR NZ fall(7) + XOR(7) + OUT(11) + DJNZ taken(13) + LD D,E(4) = 54T
const T_TOGGLE_OVERHEAD: u64 = 54;
/// Outer loop overhead per step: DEC C (4T) + JR NZ taken (12T) = 16T.
const T_OUTER_OVERHEAD: u64 = 16;

/// Note transition overhead: INC IX×4 (40T) + JP play_pattern (10T) + dispatch (~40T) + load regs (~30T).
const T_NOTE_TRANSITION: u64 = 120;

// ---------------------------------------------------------------------------
// 1. EnvelopeEngine
// ---------------------------------------------------------------------------

/// Pitch-envelope engine.
///
/// Z80 concept: after every `decay_interval` toggles, `INC E` or `DEC E`
/// (the period register). INC → pitch drops (decay, bell/pluck character).
/// DEC → pitch rises (attack transient).
///
/// ```text
/// ; Z80 outline
/// outer:
///   CALL tone_half_cycle   ; toggle + inner countdown
///   INC  (ix+toggle_cnt)
///   LD   A, (ix+toggle_cnt)
///   CP   decay_interval
///   JR   NZ, outer
///   LD   (ix+toggle_cnt), 0
///   INC  E                 ; decay_rate = +1 → period up → pitch down
/// ```
pub struct EnvelopeEngine {
    base_period: u8,
    current_period: u8,
    /// +1 = decay (pitch drops as period rises), -1 = attack (pitch rises)
    decay_rate: i8,
    /// How many toggles between period adjustments
    decay_interval: u16,
    toggle_count: u16,
    counter: u8,
    speaker: bool,
    t_count: u64,
    sample_num: u64,
}

impl EnvelopeEngine {
    pub fn new(base_period: u8, decay_rate: i8, decay_interval: u16) -> Self {
        let period = base_period.max(1);
        Self {
            base_period: period,
            current_period: period,
            decay_rate,
            decay_interval: decay_interval.max(1),
            toggle_count: 0,
            counter: period,
            speaker: false,
            t_count: 0,
            sample_num: 0,
        }
    }

    pub fn set_note(&mut self, base_period: u8) {
        let period = base_period.max(1);
        self.base_period = period;
        self.current_period = period;
        self.counter = period;
        self.toggle_count = 0;
    }

    /// Advance by one audio sample. Returns -1.0 or +1.0.
    pub fn sample(&mut self, sample_rate: u32) -> f32 {
        self.sample_num += 1;
        let target_t = (self.sample_num * CPU_CLOCK) / sample_rate as u64;

        while self.t_count < target_t {
            if self.counter == 0 {
                self.counter = self.current_period;
            }

            self.counter -= 1;

            if self.counter == 0 {
                self.t_count += T_TOGGLE_OVERHEAD;
                self.speaker = !self.speaker;
                self.counter = self.current_period;

                // period adjustment every decay_interval toggles
                self.toggle_count += 1;
                if self.toggle_count >= self.decay_interval {
                    self.toggle_count = 0;
                    let adjusted = self.current_period as i16 + self.decay_rate as i16;
                    self.current_period = adjusted.clamp(1, 255) as u8;
                    self.t_count += T_OUTER_OVERHEAD;
                }
            } else {
                self.t_count += T_PER_TICK;
            }
        }

        if self.speaker { 1.0 } else { -1.0 }
    }

    /// Render a fixed-duration note to a buffer.
    #[cfg(feature = "alloc")]
    pub fn render_note(&mut self, duration_secs: f32, sample_rate: u32) -> alloc::vec::Vec<f32> {
        let num_samples = (duration_secs * sample_rate as f32) as usize;
        (0..num_samples).map(|_| self.sample(sample_rate)).collect()
    }
}

// ---------------------------------------------------------------------------
// 2. VibratoEngine
// ---------------------------------------------------------------------------

/// Vibrato engine — LFO that wobbles the period up and down.
///
/// Z80 concept: every `lfo_speed` toggles, alternately ADD and SUB `lfo_depth`
/// from the period register (E). Gives a periodic pitch wobble.
///
/// ```text
/// ; Z80 outline
/// vibrato_tick:
///   CALL tone_half_cycle
///   INC  (ix+lfo_cnt)
///   LD   A, (ix+lfo_cnt)
///   CP   lfo_speed
///   JR   NZ, vibrato_tick
///   LD   (ix+lfo_cnt), 0
///   BIT  0, (ix+lfo_dir)  ; direction flag
///   JR   Z, add_depth
///   SUB  E, lfo_depth
///   JR   flip
/// add_depth:
///   ADD  E, lfo_depth
/// flip:
///   XOR  (ix+lfo_dir), 1
/// ```
pub struct VibratoEngine {
    base_period: u8,
    current_period: u8,
    lfo_depth: u8,
    /// Toggles between period adjustments (Z80: 256 = one outer step)
    lfo_speed: u16,
    /// Adjustments between direction flips (Z80 H register, LFO_SPEED=12)
    lfo_flip_interval: u16,
    lfo_flip_count: u16,
    /// +1 or -1; flips every lfo_flip_interval adjustments
    lfo_direction: i8,
    toggle_count: u16,
    counter: u8,
    speaker: bool,
    pub t_count: u64,
    pub sample_num: u64,
}

impl VibratoEngine {
    pub fn new(base_period: u8, lfo_depth: u8, lfo_speed: u16) -> Self {
        let period = base_period.max(1);
        Self {
            base_period: period,
            current_period: period,
            lfo_depth,
            lfo_speed: lfo_speed.max(1),
            lfo_flip_interval: lfo_speed.max(1),
            lfo_flip_count: lfo_speed.max(1),
            lfo_direction: 1,
            toggle_count: 0,
            counter: period,
            speaker: false,
            t_count: 0,
            sample_num: 0,
        }
    }

    /// Set a separate flip interval (Z80 LFO_SPEED). Adjustments happen every
    /// `lfo_speed` toggles; direction flips every `interval` adjustments.
    pub fn set_lfo_flip_interval(&mut self, interval: u16) {
        self.lfo_flip_interval = interval.max(1);
        self.lfo_flip_count = self.lfo_flip_interval;
    }

    pub fn set_note(&mut self, base_period: u8) {
        let period = base_period.max(1);
        self.base_period = period;
        self.current_period = period;
        self.counter = period;
        self.toggle_count = 0;
        self.lfo_flip_count = self.lfo_flip_interval;
        self.lfo_direction = 1;
    }

    /// Advance by one audio sample. Returns -1.0 or +1.0.
    pub fn sample(&mut self, sample_rate: u32) -> f32 {
        self.sample_num += 1;
        let target_t = (self.sample_num * CPU_CLOCK) / sample_rate as u64;

        while self.t_count < target_t {
            if self.counter == 0 {
                self.counter = self.current_period;
            }

            self.counter -= 1;

            if self.counter == 0 {
                self.t_count += T_TOGGLE_OVERHEAD;
                self.speaker = !self.speaker;
                self.counter = self.current_period;

                self.toggle_count += 1;
                if self.toggle_count >= self.lfo_speed {
                    self.toggle_count = 0;

                    // Check direction flip (Z80: DEC H, flip when H reaches 0)
                    self.lfo_flip_count -= 1;
                    if self.lfo_flip_count == 0 {
                        self.lfo_flip_count = self.lfo_flip_interval;
                        self.lfo_direction = -self.lfo_direction;
                    }

                    let adjusted = self.current_period as i16
                        + (self.lfo_depth as i16 * self.lfo_direction as i16);
                    self.current_period = adjusted.clamp(2, 254) as u8;
                    self.t_count += T_OUTER_OVERHEAD;
                }
            } else {
                self.t_count += T_PER_TICK;
            }
        }

        if self.speaker { 1.0 } else { -1.0 }
    }

    #[cfg(feature = "alloc")]
    pub fn render_note(&mut self, duration_secs: f32, sample_rate: u32) -> alloc::vec::Vec<f32> {
        let num_samples = (duration_secs * sample_rate as f32) as usize;
        (0..num_samples).map(|_| self.sample(sample_rate)).collect()
    }
}

// ---------------------------------------------------------------------------
// 3. AccentEngine
// ---------------------------------------------------------------------------

/// Accent engine — two amplitude levels via Z80 port $FE control.
///
/// Z80 concept: `XOR $18` drives EAR (bit 4) + MIC (bit 3) = louder.
/// `XOR $10` drives EAR only = quieter.
///
/// In Rust/audio we model this as amplitude: accented = ±1.0, quiet = ±0.5.
pub struct AccentEngine {
    period: u8,
    counter: u8,
    /// true = loud (±1.0), false = quiet (±0.5)
    accented: bool,
    speaker: bool,
    t_count: u64,
    sample_num: u64,
}

impl AccentEngine {
    pub fn new(period: u8, accented: bool) -> Self {
        let p = period.max(1);
        Self {
            period: p,
            counter: p,
            accented,
            speaker: false,
            t_count: 0,
            sample_num: 0,
        }
    }

    pub fn set_note(&mut self, period: u8, accented: bool) {
        self.period = period.max(1);
        self.counter = self.period;
        self.accented = accented;
    }

    /// Advance by one audio sample. Returns ±1.0 (accented) or ±0.5 (quiet).
    pub fn sample(&mut self, sample_rate: u32) -> f32 {
        self.sample_num += 1;
        let target_t = (self.sample_num * CPU_CLOCK) / sample_rate as u64;

        while self.t_count < target_t {
            if self.counter == 0 {
                self.counter = self.period;
            }

            self.counter -= 1;

            if self.counter == 0 {
                self.t_count += T_TOGGLE_OVERHEAD;
                self.speaker = !self.speaker;
                self.counter = self.period;
            } else {
                self.t_count += T_PER_TICK;
            }
        }

        let amplitude: f32 = if self.accented { 1.0 } else { 0.5 };
        if self.speaker { amplitude } else { -amplitude }
    }

    /// Render a sequence of notes. Each entry: (period, duration_toggles, accented).
    ///
    /// `duration_toggles` = number of speaker toggles for this note.
    #[cfg(feature = "alloc")]
    pub fn render_note_table(notes: &[(u8, u8, bool)], sample_rate: u32) -> alloc::vec::Vec<f32> {
        let mut output = alloc::vec::Vec::new();
        let mut engine = AccentEngine::new(128, false);
        let mut t_target: u64 = 0;

        for (i, &(period, duration, accented)) in notes.iter().enumerate() {
            engine.set_note(period, accented);

            if i > 0 {
                t_target += T_NOTE_TRANSITION;
            }

            let half_cycle_t: u64 =
                ((period.max(1) as u64 - 1) * T_PER_TICK) + T_TOGGLE_OVERHEAD;
            let total_toggles = duration as u64 * 256;
            t_target += total_toggles * half_cycle_t;
            t_target += duration as u64 * T_OUTER_OVERHEAD;

            loop {
                let next_sample = engine.sample_num + 1;
                let next_t = (next_sample * CPU_CLOCK) / sample_rate as u64;
                if next_t > t_target {
                    break;
                }
                output.push(engine.sample(sample_rate));
            }
        }

        output
    }
}

// ---------------------------------------------------------------------------
// 4. ToneNoiseMixEngine
// ---------------------------------------------------------------------------

/// Tone + noise mix engine.
///
/// Z80 concept: alternate between period-counter (tone) and a PRNG (noise)
/// every Nth iteration. Low mix_ratio = lots of noise. High = nearly pure tone.
///
/// PRNG is a 32-bit Galois LFSR split across HL + DE (same as Engine 3):
///   HL holds high 16 bits, DE holds low 16 bits.
///   Each step: shift right, XOR with polynomial if bit 0 was set.
/// Polynomial: 0x80200003 (taps at 31, 21, 1, 0).
pub struct ToneNoiseMixEngine {
    // Tone part (Engine 1 core)
    period: u8,
    tone_counter: u8,
    // Noise PRNG (32-bit Galois LFSR split as HL:DE)
    noise_hl: u16,
    noise_de: u16,
    /// Every Nth iteration uses noise output instead of tone (2=gritty, 8=clean)
    mix_ratio: u8,
    iteration: u8,
    speaker: bool,
    t_count: u64,
    sample_num: u64,
}

impl ToneNoiseMixEngine {
    pub fn new(period: u8, mix_ratio: u8) -> Self {
        let p = period.max(1);
        Self {
            period: p,
            tone_counter: p,
            noise_hl: 0xACE1,
            noise_de: 0x2157,
            mix_ratio: mix_ratio.max(1),
            iteration: 0,
            speaker: false,
            t_count: 0,
            sample_num: 0,
        }
    }

    pub fn set_note(&mut self, period: u8) {
        self.period = period.max(1);
        self.tone_counter = self.period;
    }

    /// Advance the 32-bit Galois LFSR one step. Returns the output bit.
    fn prng_step(&mut self) -> bool {
        // Treat HL:DE as a single u32
        let state: u32 = ((self.noise_hl as u32) << 16) | (self.noise_de as u32);
        let bit = state & 1;
        let next = if bit == 1 {
            (state >> 1) ^ 0x80200003
        } else {
            state >> 1
        };
        self.noise_hl = (next >> 16) as u16;
        self.noise_de = (next & 0xFFFF) as u16;
        bit != 0
    }

    /// Advance by one audio sample. Returns -1.0 or +1.0.
    pub fn sample(&mut self, sample_rate: u32) -> f32 {
        self.sample_num += 1;
        let target_t = (self.sample_num * CPU_CLOCK) / sample_rate as u64;

        while self.t_count < target_t {
            if self.tone_counter == 0 {
                self.tone_counter = self.period;
            }

            self.tone_counter -= 1;

            if self.tone_counter == 0 {
                self.t_count += T_TOGGLE_OVERHEAD;
                self.tone_counter = self.period;

                self.iteration = self.iteration.wrapping_add(1);
                let use_noise = self.iteration % self.mix_ratio == 0;

                if use_noise {
                    self.speaker = self.prng_step();
                } else {
                    self.speaker = !self.speaker;
                }
            } else {
                self.t_count += T_PER_TICK;
            }
        }

        if self.speaker { 1.0 } else { -1.0 }
    }

    /// Render `seconds` of audio to a buffer.
    #[cfg(feature = "alloc")]
    pub fn render_seconds(&mut self, seconds: f32, sample_rate: u32) -> alloc::vec::Vec<f32> {
        let num_samples = (seconds * sample_rate as f32) as usize;
        (0..num_samples).map(|_| self.sample(sample_rate)).collect()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // --- EnvelopeEngine ---

    fn measure_freq(samples: &[f32], sample_rate: u32) -> f64 {
        let mut crossings = 0u32;
        let mut prev = samples[0];
        for &s in &samples[1..] {
            if (s > 0.0) != (prev > 0.0) {
                crossings += 1;
            }
            prev = s;
        }
        let duration_secs = samples.len() as f64 / sample_rate as f64;
        crossings as f64 / 2.0 / duration_secs
    }

    #[test]
    fn envelope_decay_lowers_pitch() {
        // decay_rate = +1 → period increases → frequency decreases
        let sr = 44100u32;
        let mut engine = EnvelopeEngine::new(100, 1, 4);
        let early: Vec<f32> = (0..sr / 10).map(|_| engine.sample(sr)).collect();

        let mut engine2 = EnvelopeEngine::new(100, 1, 4);
        let _skip: Vec<f32> = (0..sr / 2).map(|_| engine2.sample(sr)).collect();
        let late: Vec<f32> = (0..sr / 10).map(|_| engine2.sample(sr)).collect();

        let freq_early = measure_freq(&early, sr);
        let freq_late = measure_freq(&late, sr);
        assert!(
            freq_late < freq_early,
            "decay should lower pitch over time: early={freq_early:.0}Hz late={freq_late:.0}Hz"
        );
    }

    #[test]
    fn envelope_attack_raises_pitch() {
        // decay_rate = -1 → period decreases → frequency increases
        let sr = 44100u32;
        let mut engine = EnvelopeEngine::new(200, -1, 4);
        let early: Vec<f32> = (0..sr / 10).map(|_| engine.sample(sr)).collect();

        let mut engine2 = EnvelopeEngine::new(200, -1, 4);
        let _skip: Vec<f32> = (0..sr / 2).map(|_| engine2.sample(sr)).collect();
        let late: Vec<f32> = (0..sr / 10).map(|_| engine2.sample(sr)).collect();

        let freq_early = measure_freq(&early, sr);
        let freq_late = measure_freq(&late, sr);
        assert!(
            freq_late > freq_early,
            "attack should raise pitch over time: early={freq_early:.0}Hz late={freq_late:.0}Hz"
        );
    }

    #[test]
    fn envelope_clamps_at_bounds() {
        let sr = 44100u32;

        // decay towards 255: start at 254, should clamp
        let mut engine = EnvelopeEngine::new(254, 1, 1);
        for _ in 0..sr {
            engine.sample(sr);
        }
        // u8 can't exceed 255 by type, but we verify it stays at 255 (not wrapping past)
        assert_eq!(
            engine.current_period, 255,
            "period should clamp at 255, got {}",
            engine.current_period
        );

        // attack towards 1: start at 2, should clamp
        let mut engine2 = EnvelopeEngine::new(2, -1, 1);
        for _ in 0..sr {
            engine2.sample(sr);
        }
        assert!(
            engine2.current_period >= 1,
            "period must not go below 1, got {}",
            engine2.current_period
        );
    }

    // --- VibratoEngine ---

    #[test]
    fn vibrato_oscillates_pitch() {
        // Use a slow LFO (lfo_speed=400 toggles ≈ 710ms half-cycle) with large depth (20).
        // Each 100ms window is well inside one LFO phase → measures a stable frequency.
        // Windows at the two extremes (period 108 vs 148) should differ by >60Hz.
        let sr = 44100u32;
        // base_period=128, depth=20: high extreme ~period 108, low extreme ~period 148
        let mut engine = VibratoEngine::new(128, 20, 400);
        let window = sr / 10; // 100ms windows
        let mut freqs = Vec::new();
        for _ in 0..12 {
            let samples: Vec<f32> = (0..window).map(|_| engine.sample(sr)).collect();
            freqs.push(measure_freq(&samples, sr));
        }
        let min_f = freqs.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_f = freqs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (max_f - min_f) > 30.0,
            "vibrato should wobble pitch by >30Hz across windows, range was {:.0}..{:.0}",
            min_f,
            max_f
        );
    }

    #[test]
    fn vibrato_depth_zero_is_steady() {
        let sr = 44100u32;
        let mut engine = VibratoEngine::new(128, 0, 4);
        let window = sr / 20;
        let mut freqs = Vec::new();
        for _ in 0..4 {
            let samples: Vec<f32> = (0..window).map(|_| engine.sample(sr)).collect();
            freqs.push(measure_freq(&samples, sr));
        }
        let min_f = freqs.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_f = freqs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (max_f - min_f) < 15.0,
            "zero depth should be near-steady: range {:.0}..{:.0}",
            min_f,
            max_f
        );
    }

    #[test]
    fn vibrato_speed_affects_rate() {
        // Faster LFO speed → larger frequency deviation when measured over a fixed window.
        // With a very fast LFO (speed=4), the period ping-pongs many times inside each
        // measurement window, so the measured frequency lands near the mid-point regardless.
        // With a slow LFO (speed=400), windows catch the extremes — measured range is wide.
        //
        // The property we verify: slow LFO → wide freq range; fast LFO → narrow freq range.
        let sr = 44100u32;
        let window = sr / 20; // 50ms window
        let depth = 20u8;

        let freq_range = |lfo_speed: u16| -> f64 {
            let mut engine = VibratoEngine::new(128, depth, lfo_speed);
            let mut freqs = Vec::new();
            for _ in 0..20 {
                let samples: Vec<f32> = (0..window).map(|_| engine.sample(sr)).collect();
                freqs.push(measure_freq(&samples, sr));
            }
            let min_f = freqs.iter().cloned().fold(f64::INFINITY, f64::min);
            let max_f = freqs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            max_f - min_f
        };

        let slow_range = freq_range(400); // slow LFO → wide range across windows
        let fast_range = freq_range(4);   // fast LFO → averages out → narrow range

        assert!(
            slow_range > fast_range,
            "slow LFO should show wider freq range: slow={slow_range:.0}Hz fast={fast_range:.0}Hz"
        );
    }

    // --- AccentEngine ---

    #[test]
    fn accented_is_louder() {
        let sr = 44100u32;
        let mut engine = AccentEngine::new(128, true);
        for _ in 0..1000 {
            let s = engine.sample(sr);
            assert!(
                (s.abs() - 1.0).abs() < 0.001,
                "accented output should be ±1.0, got {s}"
            );
        }
    }

    #[test]
    fn unaccented_is_quieter() {
        let sr = 44100u32;
        let mut engine = AccentEngine::new(128, false);
        for _ in 0..1000 {
            let s = engine.sample(sr);
            assert!(
                (s.abs() - 0.5).abs() < 0.001,
                "unaccented output should be ±0.5, got {s}"
            );
        }
    }

    #[test]
    fn alternating_accent_pattern() {
        let sr = 44100u32;
        // Render two notes: accented then unaccented
        let notes: &[(u8, u8, bool)] = &[(128, 2, true), (128, 2, false)];
        let buf = AccentEngine::render_note_table(notes, sr);
        // Split roughly in half and check RMS
        let mid = buf.len() / 2;
        let rms = |s: &[f32]| -> f32 {
            (s.iter().map(|x| x * x).sum::<f32>() / s.len() as f32).sqrt()
        };
        let rms_loud = rms(&buf[..mid]);
        let rms_quiet = rms(&buf[mid..]);
        assert!(
            rms_loud > rms_quiet,
            "accented half should be louder: loud_rms={rms_loud:.3} quiet_rms={rms_quiet:.3}"
        );
    }

    // --- ToneNoiseMixEngine ---

    #[test]
    fn pure_tone_at_high_ratio() {
        // mix_ratio=255: noise fires every 255 toggles → nearly pure tone
        let sr = 44100u32;
        let mut engine = ToneNoiseMixEngine::new(128, 255);
        let samples: Vec<f32> = (0..sr / 10).map(|_| engine.sample(sr)).collect();

        // Count runs (stretches of same value). Pure tone has long runs.
        let mut run_lengths: Vec<usize> = Vec::new();
        let mut run = 1usize;
        for i in 1..samples.len() {
            if samples[i] == samples[i - 1] {
                run += 1;
            } else {
                run_lengths.push(run);
                run = 1;
            }
        }
        let avg_run = run_lengths.iter().sum::<usize>() as f64 / run_lengths.len() as f64;

        // Noisy signal has very short runs; pure tone has long ones
        assert!(
            avg_run > 10.0,
            "high mix_ratio should produce long tone runs, avg={avg_run:.1}"
        );
    }

    #[test]
    fn noisy_at_low_ratio() {
        // mix_ratio=2: noise fires every 2nd toggle → lots of variation
        let sr = 44100u32;
        let mut engine = ToneNoiseMixEngine::new(128, 2);
        let samples: Vec<f32> = (0..sr / 10).map(|_| engine.sample(sr)).collect();

        let mut run_lengths: Vec<usize> = Vec::new();
        let mut run = 1usize;
        for i in 1..samples.len() {
            if samples[i] == samples[i - 1] {
                run += 1;
            } else {
                run_lengths.push(run);
                run = 1;
            }
        }
        let avg_run = run_lengths.iter().sum::<usize>() as f64 / run_lengths.len() as f64;

        // Noisy signal should have shorter average runs than pure tone
        assert!(
            avg_run < 50.0,
            "low mix_ratio should produce shorter runs (noisier), avg={avg_run:.1}"
        );
    }

    #[test]
    fn output_is_bipolar() {
        let sr = 44100u32;
        let mut engine = ToneNoiseMixEngine::new(100, 4);
        for _ in 0..2000 {
            let s = engine.sample(sr);
            assert!(
                s == 1.0 || s == -1.0,
                "output must be ±1.0 (bipolar), got {s}"
            );
        }
    }
}

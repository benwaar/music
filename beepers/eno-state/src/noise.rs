/// Noise & SFX engines — faithful ports of noise_drum.asm and sweep_sfx.asm.
///
/// Both engines use integer T-state arithmetic — no floats in the timing path.
///
/// # NoiseEngine
///
/// Ports `zx/reference/noise_drum.asm`.
/// PRNG ("el cheapo" by Shiru): `HL += 0x2157`, then `RLC H`.
/// Bit 4 of H drives the speaker (0 or 1). A pitch delay between PRNG steps
/// controls noise frequency; burst_len steps form one drum hit; a fixed gap
/// separates hits.
///
/// T-state budget per PRNG step (Z80 register ops + pitch delay + DJNZ):
///   ADD HL,DE(11) + RLC H(8) + LD A,H(4) + AND 0x10(7) + ADD A,1(7) + OUT(11) = 48T
///   Pitch delay: LD C,PITCH(7) + (PITCH-1)×16 + 11T = 18+(PITCH-1)×16 T
///   DJNZ mid-burst = 13T, last step = 8T
///   → Mid-burst: 79 + (PITCH-1)×16 T
///   → Last step:  74 + (PITCH-1)×16 T
///
/// Gap between hits: 0x2000-iteration countdown loop ≈ 212,987 T.
///
/// # SweepEngine
///
/// Ports `zx/reference/sweep_sfx.asm`.
/// Hi/lo phase structure identical to Engine 2.
/// Each phase: INNER_WAIT (fixed 4) + C (variable) DJNZ loops.
/// After each full cycle: DEC C (or INC C for Falling) → period shrinks/grows.
/// When C reaches 0: gap, restart.
///
/// T per phase with period C, inner_wait W:
///   LD A(7) + OUT(11) + LD B,W(7) + DJNZ×W + LD B,C(4) + DJNZ×C
///   = 7 + 11 + 7 + (W-1)×13+8 + 4 + (C-1)×13+8  (for W,C ≥ 1)
///   = 71 + 13×C  (with W=4 giving inner=47T)
///
/// Gap: 0x1800-iteration loop ≈ 159,739 T.

const CPU_CLOCK: u64 = 3_500_000;

// ---------------------------------------------------------------------------
// NoiseEngine
// ---------------------------------------------------------------------------

/// Gap between hits: LD HL,0x2000 + DEC HL / LD A,H / OR L / JR NZ loop.
/// 8191 iterations × 26T + 1 × 21T = 212,987 T.
const NOISE_GAP_T: u64 = 212_987;

/// T-states for one mid-burst PRNG step (DJNZ taken = 13T).
fn noise_step_t_mid(pitch: u8) -> u64 {
    79 + (pitch.max(1) as u64 - 1) * 16
}

/// T-states for the last PRNG step in a burst (DJNZ fall = 8T, saves 5T).
fn noise_step_t_last(pitch: u8) -> u64 {
    74 + (pitch.max(1) as u64 - 1) * 16
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum NoiseState {
    Burst,
    Gap,
}

/// PRNG noise engine — percussion via pseudo-random speaker toggles.
///
/// Maps directly to `zx/reference/noise_drum.asm`.
/// - `pitch`: delay between toggles (1 = hiss/hi-hat, 3 = snare, 12 = kick body).
/// - `burst_len`: number of PRNG steps per hit (80 in the reference).
pub struct NoiseEngine {
    /// PRNG accumulator (HL register pair in Z80).
    hl: u16,
    /// PRNG increment (DE = 0x2157, constant).
    de: u16,
    /// Pitch: delay iters between toggles (≥1; maps to Z80 C register in pitch loop).
    pitch: u8,
    /// Number of PRNG steps per drum hit (Z80 B = BURST_LEN).
    burst_len: u8,
    /// Steps remaining in the current burst.
    burst_counter: u8,
    state: NoiseState,
    /// Absolute T-state at which the gap ends (valid only in Gap state).
    t_gap_end: u64,
    /// Current 1-bit speaker output.
    speaker: bool,
    /// Cumulative T-state clock.
    t_count: u64,
    /// Number of audio samples produced so far.
    sample_num: u64,
}

impl NoiseEngine {
    /// Create a new NoiseEngine.
    ///
    /// - `pitch`: controls noise timbre (1–255; smaller = higher frequency).
    /// - `burst_len`: toggles per hit (reference: 80).
    pub fn new(pitch: u8, burst_len: u8) -> Self {
        let pitch = pitch.max(1);
        Self {
            hl: 0x0001,          // Z80 seeds HL = 1 at START
            de: 0x2157,          // el cheapo PRNG increment
            pitch,
            burst_len,
            burst_counter: burst_len,
            state: NoiseState::Burst,
            t_gap_end: 0,
            speaker: false,
            t_count: 0,
            sample_num: 0,
        }
    }

    /// Advance by one audio sample. Returns -1.0 or +1.0.
    pub fn sample(&mut self, sample_rate: u32) -> f32 {
        self.sample_num += 1;
        let target_t = (self.sample_num * CPU_CLOCK) / sample_rate as u64;

        while self.t_count < target_t {
            match self.state {
                NoiseState::Burst => {
                    // --- PRNG step (matches Z80 inner loop) ---
                    // ADD HL, DE
                    self.hl = self.hl.wrapping_add(self.de);
                    // RLC H — rotate_left(1) on the high byte
                    let h = (self.hl >> 8) as u8;
                    let h_rotated = h.rotate_left(1);
                    self.hl = (self.hl & 0x00FF) | ((h_rotated as u16) << 8);
                    // AND 0x10 — bit 4 of H → speaker state
                    self.speaker = (h_rotated & 0x10) != 0;

                    // Advance T-states
                    let is_last = self.burst_counter == 1;
                    let step_t = if is_last {
                        noise_step_t_last(self.pitch)
                    } else {
                        noise_step_t_mid(self.pitch)
                    };
                    self.t_count += step_t;
                    self.burst_counter -= 1;

                    if self.burst_counter == 0 {
                        // Burst complete — enter gap (speaker off, matches OUT 0x01)
                        self.speaker = false;
                        self.t_gap_end = self.t_count + NOISE_GAP_T;
                        self.state = NoiseState::Gap;
                    }
                }

                NoiseState::Gap => {
                    if self.t_count < self.t_gap_end {
                        // Fast-forward to end of gap (or to target_t, whichever is sooner)
                        self.t_count = self.t_gap_end.min(target_t);
                    } else {
                        // Gap done — restart burst (Z80 JP START reseeds HL and reloads B)
                        self.hl = 0x0001;
                        self.burst_counter = self.burst_len;
                        self.state = NoiseState::Burst;
                    }
                }
            }
        }

        if self.speaker { 1.0 } else { -1.0 }
    }

    /// Render `num_hits` complete drum hits to an audio buffer.
    ///
    /// Each hit = one burst + one gap. Useful for auditioning a single
    /// sample rather than a continuous pattern.
    #[cfg(feature = "alloc")]
    pub fn render_hits(num_hits: u32, pitch: u8, burst_len: u8, sample_rate: u32) -> alloc::vec::Vec<f32> {
        let mut engine = NoiseEngine::new(pitch, burst_len);
        // Duration: num_hits × (burst T + gap T)
        let step_t = noise_step_t_mid(pitch.max(1));
        let burst_t = step_t * burst_len as u64;
        let total_t = (burst_t + NOISE_GAP_T) * num_hits as u64;
        let total_samples = (total_t * sample_rate as u64) / CPU_CLOCK + 1;
        (0..total_samples).map(|_| engine.sample(sample_rate)).collect()
    }
}

// ---------------------------------------------------------------------------
// SweepEngine
// ---------------------------------------------------------------------------

/// Gap between sweeps: LD HL,0x1800 + loop.
/// 6143 iterations × 26T + 1 × 21T = 159,739 T.
const SWEEP_GAP_T: u64 = 159_739;

/// T-states for one phase at period C with inner_wait W (both ≥ 1).
///
/// Z80 cost: LD A(7) + OUT(11) + LD B,W(7) + DJNZ×W + LD B,C(4) + DJNZ×C
/// inner loop (W iters): (W-1)×13 + 8
/// C loop (C iters):     (C-1)×13 + 8
/// Total: 29 + (W-1)×13+8 + (C-1)×13+8 = 29+13W-5+13C-5 = 19+13W+13C
/// With W=4: 71 + 13×C (matches the ASM comment in the prompt)
fn sweep_phase_t(period: u8, inner_wait: u8) -> u64 {
    let w = inner_wait.max(1) as u64;
    let c = period.max(1) as u64;
    29 + (w - 1) * 13 + 8 + (c - 1) * 13 + 8
}

/// Sweep direction: rising = DEC C per cycle (pitch up), falling = INC C (pitch down).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SweepDirection {
    /// Period decreases each cycle → frequency rises (DEC C in Z80).
    Rising,
    /// Period increases each cycle → frequency falls (INC C in Z80).
    Falling,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum SweepPhase {
    Hi,
    Lo,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum SweepState {
    Running(SweepPhase),
    Gap,
}

/// Sweep SFX engine — rising/falling pitch effect (laser/explosion).
///
/// Maps to `zx/reference/sweep_sfx.asm`.
/// - `start_period`: initial C value (high = starts low, e.g. 0xC0).
/// - `inner_wait`: fixed inner DJNZ count (4 in reference).
/// - `direction`: Rising (DEC C → pitch up) or Falling (INC C → pitch down).
pub struct SweepEngine {
    start_period: u8,
    current_period: u8,
    inner_wait: u8,
    direction: SweepDirection,
    state: SweepState,
    /// Absolute T at which the current phase ends.
    t_phase_end: u64,
    /// Absolute T at which the gap ends.
    t_gap_end: u64,
    speaker: bool,
    t_count: u64,
    sample_num: u64,
}

impl SweepEngine {
    /// Create a SweepEngine.
    ///
    /// - `start_period`: starting period C (reference: 0xC0).
    /// - `inner_wait`: fixed inner delay (reference: 4).
    /// - `direction`: Rising or Falling.
    pub fn new(start_period: u8, inner_wait: u8, direction: SweepDirection) -> Self {
        let inner_wait = inner_wait.max(1);
        let t_phase_end = sweep_phase_t(start_period, inner_wait);
        Self {
            start_period,
            current_period: start_period,
            inner_wait,
            direction,
            state: SweepState::Running(SweepPhase::Hi),
            t_phase_end,
            t_gap_end: 0,
            speaker: true,  // first OUT is HIGH (0x11)
            t_count: 0,
            sample_num: 0,
        }
    }

    /// Step current_period by one according to direction.
    /// Returns `true` if the sweep should continue, `false` if it reached zero.
    fn step_period(&mut self) -> bool {
        match self.direction {
            SweepDirection::Rising => {
                // DEC C; JR NZ — stop when C wraps to 0
                self.current_period = self.current_period.wrapping_sub(1);
                self.current_period != 0
            }
            SweepDirection::Falling => {
                // INC C; JR NZ — stop when C wraps to 0 (overflow from 255)
                self.current_period = self.current_period.wrapping_add(1);
                self.current_period != 0
            }
        }
    }

    /// Advance by one audio sample. Returns -1.0 or +1.0.
    pub fn sample(&mut self, sample_rate: u32) -> f32 {
        self.sample_num += 1;
        let target_t = (self.sample_num * CPU_CLOCK) / sample_rate as u64;

        while self.t_count < target_t {
            match self.state {
                SweepState::Running(phase) => {
                    if self.t_count < self.t_phase_end {
                        // Advance to end of phase (or target, whichever comes first)
                        self.t_count = self.t_phase_end.min(target_t);
                    } else {
                        // Phase complete — toggle speaker, advance to next phase
                        self.speaker = !self.speaker;
                        match phase {
                            SweepPhase::Hi => {
                                // Transition to Lo phase (same period)
                                let phase_t = sweep_phase_t(self.current_period, self.inner_wait);
                                self.t_phase_end = self.t_count + phase_t;
                                self.state = SweepState::Running(SweepPhase::Lo);
                            }
                            SweepPhase::Lo => {
                                // After Lo: DEC/INC C (4T) + JR NZ (12T/7T)
                                let continue_sweep = self.step_period();
                                if continue_sweep {
                                    // DEC C (4T) + JR NZ taken (12T) = 16T, then Hi phase
                                    self.t_count += 16;
                                    let phase_t = sweep_phase_t(self.current_period, self.inner_wait);
                                    self.t_phase_end = self.t_count + phase_t;
                                    self.state = SweepState::Running(SweepPhase::Hi);
                                } else {
                                    // DEC C (4T) + JR NZ fall (7T) = 11T, then gap
                                    self.t_count += 11;
                                    self.speaker = false;
                                    self.t_gap_end = self.t_count + SWEEP_GAP_T;
                                    self.state = SweepState::Gap;
                                }
                            }
                        }
                    }
                }

                SweepState::Gap => {
                    if self.t_count < self.t_gap_end {
                        self.t_count = self.t_gap_end.min(target_t);
                    } else {
                        // Restart sweep — Z80 reloads C = START_PERIOD, EI, JP START
                        self.current_period = self.start_period;
                        self.speaker = true;
                        let phase_t = sweep_phase_t(self.current_period, self.inner_wait);
                        self.t_phase_end = self.t_count + phase_t;
                        self.state = SweepState::Running(SweepPhase::Hi);
                    }
                }
            }
        }

        if self.speaker { 1.0 } else { -1.0 }
    }

    /// Render `num_sweeps` complete sweeps to an audio buffer.
    #[cfg(feature = "alloc")]
    pub fn render_sweeps(
        num_sweeps: u32,
        start_period: u8,
        inner_wait: u8,
        direction: SweepDirection,
        sample_rate: u32,
    ) -> alloc::vec::Vec<f32> {
        let mut engine = SweepEngine::new(start_period, inner_wait, direction);
        // Rough upper bound: sum of all phase durations + gap
        // For Rising: sum over C = start_period down to 1 of 2×phase_t(C)
        // Phase_t(C) = 71 + 13C with inner=4 → average ≈ 71 + 13*(start/2)
        let total_t_one_sweep: u64 = (1..=start_period as u64)
            .map(|c| 2 * sweep_phase_t(c as u8, inner_wait.max(1)))
            .sum::<u64>()
            + SWEEP_GAP_T;
        let total_t = total_t_one_sweep * num_sweeps as u64;
        let total_samples = (total_t * sample_rate as u64) / CPU_CLOCK + 1;
        (0..total_samples).map(|_| engine.sample(sample_rate)).collect()
    }

    /// Approximate frequency at a given period value (useful for assertions).
    ///
    /// One full cycle = 2 phases at current period.
    pub fn freq_for_period(period: u8, inner_wait: u8) -> f64 {
        if period == 0 {
            return 0.0;
        }
        let full_cycle_t = 2 * sweep_phase_t(period, inner_wait);
        CPU_CLOCK as f64 / full_cycle_t as f64
    }
}

// ---------------------------------------------------------------------------
// Pattern renderer — combined Engine 3 demo (matches beeper.asm pattern table)
// ---------------------------------------------------------------------------

/// Pattern entry types matching the Z80 beeper.asm format.
#[derive(Debug, Clone, Copy)]
pub enum PatternEntry {
    /// Noise drum hit: pitch delay, burst length.
    Noise { pitch: u8, burst_len: u8 },
    /// Rising sweep (DEC C): start period, inner wait.
    SweepUp { start_period: u8, inner_wait: u8 },
    /// Falling sweep (INC C): start period, inner wait.
    SweepDown { start_period: u8, inner_wait: u8 },
    /// Timed silence gap: duration as 16-bit value (hi*256+lo iterations of the gap loop).
    Gap { hi: u8, lo: u8 },
}

/// Gap loop T-states: (iters-1)*26 + 21 for the DEC HL / LD A,H / OR L / JR NZ loop,
/// plus setup (XOR A + OUT + LD H + LD L ≈ 30T) and dispatch overhead (~60T).
fn gap_t(hi: u8, lo: u8) -> u64 {
    let iters = (hi as u64) * 256 + lo as u64;
    if iters == 0 { return 0; }
    let loop_t = (iters - 1) * 26 + 21;
    loop_t + 90
}

/// Dispatch overhead between pattern entries: IX advance (INC IX × 3 = 30T)
/// + JP play_pattern (10T) + LD A,(IX) + CP + JR dispatch (~40T).
const T_DISPATCH: u64 = 80;

/// Noise entry overhead before the PRNG loop:
/// LD HL,0x0001 (10T) + LD DE,PRNG_INC (10T) + LD B,(IX+2) (19T) = 39T.
const T_NOISE_ENTRY: u64 = 39;

/// Sweep entry overhead: LD C,(IX+1) = 19T.
const T_SWEEP_ENTRY: u64 = 19;

/// Sweep cycle overhead: DEC/INC C (4T) + JR NZ taken (12T) = 16T.
const T_SWEEP_CYCLE: u64 = 16;

/// Sweep end overhead: DEC/INC C (4T) + JR NZ not-taken (7T) + XOR A (4T) + OUT (11T) = 26T.
const T_SWEEP_END: u64 = 26;

/// Render a pattern of noise and sweep entries to audio, matching the Z80 beeper.asm.
#[cfg(feature = "alloc")]
pub fn render_pattern(entries: &[PatternEntry], sample_rate: u32) -> alloc::vec::Vec<f32> {
    let mut output = alloc::vec::Vec::new();
    let mut abs_t: u64 = 0;
    let mut sample_num: u64 = 0;

    for (i, entry) in entries.iter().enumerate() {
        if i > 0 {
            abs_t += T_DISPATCH;
        }

        match *entry {
            PatternEntry::Noise { pitch, burst_len } => {
                abs_t += T_NOISE_ENTRY;
                let p = pitch.max(1);
                let bl = burst_len.max(1);
                let mut engine = NoiseEngine::new(p, bl);
                engine.t_count = abs_t;
                engine.sample_num = sample_num;

                let mid = noise_step_t_mid(p);
                let last = noise_step_t_last(p);
                let burst_t = (bl as u64 - 1) * mid + last;
                abs_t += burst_t;

                while ((sample_num + 1) * CPU_CLOCK) / sample_rate as u64 <= abs_t {
                    output.push(engine.sample(sample_rate));
                    sample_num = engine.sample_num;
                }
            }

            PatternEntry::SweepUp { start_period, inner_wait } => {
                abs_t += T_SWEEP_ENTRY;
                let iw = inner_wait.max(1);
                let mut engine = SweepEngine::new(start_period, iw, SweepDirection::Rising);
                engine.t_count = abs_t;
                engine.sample_num = sample_num;

                let sweep_t: u64 = (1..=start_period as u64)
                    .map(|c| 2 * sweep_phase_t(c as u8, iw) + T_SWEEP_CYCLE)
                    .sum::<u64>();
                abs_t += sweep_t + T_SWEEP_END - T_SWEEP_CYCLE; // last cycle: no JR NZ taken

                while ((sample_num + 1) * CPU_CLOCK) / sample_rate as u64 <= abs_t {
                    output.push(engine.sample(sample_rate));
                    sample_num = engine.sample_num;
                }
            }

            PatternEntry::SweepDown { start_period, inner_wait } => {
                abs_t += T_SWEEP_ENTRY;
                let iw = inner_wait.max(1);
                let mut engine = SweepEngine::new(start_period, iw, SweepDirection::Falling);
                engine.t_count = abs_t;
                engine.sample_num = sample_num;

                // INC C from start_period until wrap to 0: 256 - start_period cycles
                let num_cycles = 256u64 - start_period as u64;
                let sweep_t: u64 = (0..num_cycles)
                    .map(|i| {
                        let c = ((start_period as u64 + i) & 0xFF) as u8;
                        2 * sweep_phase_t(c.max(1), iw) + T_SWEEP_CYCLE
                    })
                    .sum::<u64>();
                abs_t += sweep_t + T_SWEEP_END - T_SWEEP_CYCLE;

                while ((sample_num + 1) * CPU_CLOCK) / sample_rate as u64 <= abs_t {
                    output.push(engine.sample(sample_rate));
                    sample_num = engine.sample_num;
                }
            }

            PatternEntry::Gap { hi, lo } => {
                abs_t += gap_t(hi, lo);
                // Emit silence samples during the gap
                while ((sample_num + 1) * CPU_CLOCK) / sample_rate as u64 <= abs_t {
                    output.push(-1.0);
                    sample_num += 1;
                }
            }
        }
    }

    output
}

/// The Engine 3 demo pattern — matches the PATTERN table in beeper.asm.
pub const ENGINE3_DEMO: [PatternEntry; 15] = [
    PatternEntry::Noise { pitch: 1, burst_len: 40 },
    PatternEntry::Gap { hi: 0x10, lo: 0x00 },
    PatternEntry::Noise { pitch: 3, burst_len: 80 },
    PatternEntry::Gap { hi: 0x10, lo: 0x00 },
    PatternEntry::Noise { pitch: 12, burst_len: 120 },
    PatternEntry::Gap { hi: 0x20, lo: 0x00 },
    PatternEntry::Noise { pitch: 1, burst_len: 40 },
    PatternEntry::Gap { hi: 0x10, lo: 0x00 },
    PatternEntry::Noise { pitch: 3, burst_len: 80 },
    PatternEntry::Gap { hi: 0x10, lo: 0x00 },
    PatternEntry::Noise { pitch: 12, burst_len: 120 },
    PatternEntry::Gap { hi: 0x20, lo: 0x00 },
    PatternEntry::SweepUp { start_period: 0xC0, inner_wait: 4 },
    PatternEntry::Gap { hi: 0x20, lo: 0x00 },
    PatternEntry::SweepDown { start_period: 0x10, inner_wait: 4 },
];

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // --- NoiseEngine ---

    #[test]
    fn noise_output_is_bipolar() {
        let mut engine = NoiseEngine::new(3, 80);
        for _ in 0..10_000 {
            let s = engine.sample(44100);
            assert!(s == 1.0 || s == -1.0, "noise output must be +1 or -1, got {s}");
        }
    }

    #[test]
    fn noise_is_not_constant() {
        // PRNG should produce varying output — not stuck at one value
        let mut engine = NoiseEngine::new(3, 80);
        let first = engine.sample(44100);
        let mut changed = false;
        for _ in 0..10_000 {
            if engine.sample(44100) != first {
                changed = true;
                break;
            }
        }
        assert!(changed, "noise output must change — PRNG might be stuck");
    }

    #[test]
    fn pitch_affects_frequency() {
        // Higher pitch value = longer delay between toggles = lower noise frequency.
        // The gap (212,987 T) dwarfs a short burst, so we measure crossings only
        // within the first burst window (before either engine hits its gap).
        //
        // With burst_len=255:
        //   pitch=1:  burst = 255 × 79T  = 20,145T → ~254 samples at 44.1kHz
        //   pitch=12: burst = 255 × 255T = 65,025T → ~820 samples
        // Use 200 samples: safely inside the burst for both.
        //
        // Expected crossings (each PRNG step has ~50% chance of toggling bit 4):
        //   pitch=1  → ~1 sample/step → ~200 PRNG steps → ~100 crossings
        //   pitch=12 → ~3.2 samples/step → ~63 PRNG steps → ~31 crossings
        let sample_rate = 44100u32;
        let check_samples = 200usize;

        let count_crossings = |pitch: u8| {
            let mut engine = NoiseEngine::new(pitch, 255);
            let buf: Vec<f32> = (0..check_samples).map(|_| engine.sample(sample_rate)).collect();
            buf.windows(2).filter(|w| (w[0] > 0.0) != (w[1] > 0.0)).count()
        };

        let high_pitch_crossings = count_crossings(1);  // pitch=1 → fast noise
        let low_pitch_crossings = count_crossings(12);  // pitch=12 → slow noise

        assert!(
            high_pitch_crossings > low_pitch_crossings,
            "pitch=1 (hiss) should toggle faster than pitch=12 (kick) within burst; \
             got {high_pitch_crossings} vs {low_pitch_crossings} crossings in {check_samples} samples"
        );
    }

    #[test]
    fn burst_has_finite_length() {
        // After burst_len PRNG steps the engine goes silent (speaker=false in gap).
        // With a very short burst (burst_len=4) and slow pitch (large T per step),
        // we should see silence within a bounded number of samples.
        let sample_rate = 44100u32;
        let mut engine = NoiseEngine::new(3, 4); // 4-step burst

        // Render enough samples to cover the burst (4 steps × ~111T ≈ 444T @ 44.1kHz)
        // plus some. The gap is -1.0 (speaker off).
        let burst_t = 4 * noise_step_t_mid(3);
        let burst_samples = (burst_t * sample_rate as u64) / CPU_CLOCK + 100;

        let buf: Vec<f32> = (0..burst_samples).map(|_| engine.sample(sample_rate)).collect();

        // Last portion of the buffer (in the gap) must be all -1.0 (silence)
        let tail = &buf[buf.len() / 2..];
        let silent = tail.iter().all(|&s| s == -1.0);
        assert!(silent, "burst must end in silence (gap); tail was not all -1.0");
    }

    // --- SweepEngine ---

    #[test]
    fn sweep_output_is_bipolar() {
        let mut engine = SweepEngine::new(0xC0, 4, SweepDirection::Rising);
        for _ in 0..10_000 {
            let s = engine.sample(44100);
            assert!(s == 1.0 || s == -1.0, "sweep output must be +1 or -1, got {s}");
        }
    }

    #[test]
    fn sweep_pitch_rises() {
        // Rising sweep: frequency increases over time (DEC C → period shrinks).
        // Use start_period=0xC0 so the sweep (≈6453 samples) is >> the gap (≈2015 samples).
        // Compare Q1 (early, slow) vs Q3 (late, fast) — both fall within the sweep portion.
        //
        // With start_period=0xC0=192, one sweep renders ≈8469 samples total.
        // Sweep portion: samples 0–6452 (76% of render).
        // Quarter = 2117 samples. Q1=0–2117, Q3=4234–6351 — both inside sweep.
        let sample_rate = 44100u32;
        let start_period = 0xC0u8;
        let buf = SweepEngine::render_sweeps(1, start_period, 4, SweepDirection::Rising, sample_rate);

        let quarter = buf.len() / 4;
        // Q1: slow (high period), Q3: fast (low period) — sweep is complete before Q4
        let first_q = &buf[..quarter];
        let third_q = &buf[2 * quarter..3 * quarter];

        let crossings = |slice: &[f32]| {
            slice.windows(2).filter(|w| (w[0] > 0.0) != (w[1] > 0.0)).count()
        };

        let early = crossings(first_q);
        let late = crossings(third_q);

        assert!(
            late > early,
            "rising sweep: Q3 (fast end) should have more crossings than Q1 (slow start); \
             early={early} late={late} (buf_len={})", buf.len()
        );
    }

    #[test]
    fn sweep_pitch_falls() {
        // Falling sweep: frequency decreases over time.
        let sample_rate = 44100u32;
        let start_period = 0x10u8; // start at a mid period, increment to 0 (256 wrap)
        let buf = SweepEngine::render_sweeps(1, start_period, 4, SweepDirection::Falling, sample_rate);

        let quarter = buf.len() / 4;
        let first_q = &buf[..quarter];
        let last_q = &buf[2 * quarter..3 * quarter];

        let crossings = |slice: &[f32]| {
            slice.windows(2).filter(|w| (w[0] > 0.0) != (w[1] > 0.0)).count()
        };

        let early = crossings(first_q);
        let late = crossings(last_q);

        assert!(
            early > late,
            "falling sweep: earlier portion should have more crossings (higher freq); \
             early={early} late={late}"
        );
    }

    #[test]
    fn sweep_restarts_after_completion() {
        // After one full sweep + gap, the second sweep should produce the same
        // frequency pattern as the first. We compare crossing counts (not exact
        // samples) because T-state → sample quantization can shift by ±1 sample
        // at the boundary, making exact equality fragile.
        let sample_rate = 44100u32;
        let start_period = 0x40u8;

        let count_crossings = |buf: &[f32]| {
            buf.windows(2).filter(|w| (w[0] > 0.0) != (w[1] > 0.0)).count()
        };

        let one_sweep = SweepEngine::render_sweeps(1, start_period, 4, SweepDirection::Rising, sample_rate);
        let two_sweeps = SweepEngine::render_sweeps(2, start_period, 4, SweepDirection::Rising, sample_rate);

        let n = one_sweep.len();
        // The two-sweep render should be ~2× the one-sweep render
        assert!(
            two_sweeps.len() >= 2 * n - 2,
            "two sweeps should produce ~2× samples; got {} vs 2×{}", two_sweeps.len(), n
        );

        // First sweep: same crossing count in both renders
        let c1_first = count_crossings(&one_sweep);
        let c2_first = count_crossings(&two_sweeps[..n]);
        assert_eq!(c1_first, c2_first, "first sweep crossing counts must match");

        // Second sweep in two_sweeps should match first sweep (same pattern)
        // Allow ±5 crossings tolerance for boundary rounding
        let c2_second = count_crossings(&two_sweeps[n..2 * n]);
        let diff = (c2_second as i64 - c1_first as i64).unsigned_abs();
        assert!(
            diff <= 5,
            "second sweep should have same crossing count as first; \
             first={c1_first} second={c2_second} diff={diff}"
        );
    }

    #[test]
    fn sweep_freq_for_period_formula() {
        // With inner_wait=4, period=0x40=64:
        // phase_t = 29 + 3*13 + 8 + 63*13 + 8 = 29+39+8+819+8 = 903T
        // full_cycle = 2×903 = 1806T
        // freq = 3_500_000 / 1806 ≈ 1937 Hz
        let f = SweepEngine::freq_for_period(64, 4);
        let expected = CPU_CLOCK as f64 / (2.0 * sweep_phase_t(64, 4) as f64);
        assert!(
            (f - expected).abs() < 1.0,
            "freq_for_period mismatch: got {f:.1}, expected {expected:.1}"
        );
        // Reasonableness: should be in audible range (20–20kHz)
        assert!(f > 20.0 && f < 20_000.0, "freq {f:.0} Hz out of audible range");
    }
}

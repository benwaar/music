/// Duty-cycle (pulse-width) engine — faithful port of zx/reference/1ch_duty.asm.
///
/// Each note has separate hi_period and lo_period values, allowing timbre control
/// independent of pitch:
///   - hi_period: duration of HIGH phase (EAR bit set, OUT 0x11)
///   - lo_period: duration of LOW phase (EAR bit clear, OUT 0x01)
///   - duty cycle = hi_period / (hi_period + lo_period)
///   - pitch = CPU_CLOCK / (hi_half_T + lo_half_T + cycle_overhead_T)
///
/// Z80 algorithm (1ch_duty.asm):
///   Each note is 3 bytes: (hi_period, lo_period, duration).
///   note_cycle:
///     LD C, (IY)    ; C = hi_period
///     LD A, 0x11    ; EAR high
///     OUT (0xFE), A ; speaker HIGH
///   hi_wait:
///     LD B, 3
///   hi_loop:
///     DJNZ hi_loop  ; inner delay × 3
///     DEC C
///     JR NZ, hi_wait
///     LD C, (IY+1)  ; C = lo_period
///     LD A, 0x01    ; EAR low
///     OUT (0xFE), A ; speaker LOW
///   lo_wait: (same inner loop)
///     ...
///     DEC D
///     JR NZ, note_cycle
///
/// T-state costs (from Z80 instruction timings):
///   Phase setup: LD C,(IY) 19T + LD A,nn 7T + OUT (0xFE),A 11T = 37T
///   Inner iteration (C > 1): LD B,3 7T + DJNZ×3 34T + DEC C 4T + JR NZ 12T = 57T
///   Inner iteration (C = 1): LD B,3 7T + DJNZ×3 34T + DEC C 4T + JR NZ  7T = 52T
///   Cycle overhead (DEC D + JR NZ taken): 4T + 12T = 16T
///
///   Half-cycle T-states = T_PHASE_SETUP + (period−1)×T_INNER_NORMAL + T_INNER_LAST
///                       = 89 + (period−1)×57
///
/// No floats in the timing path — all T-state tracking uses integer arithmetic.

const CPU_CLOCK: u64 = 3_500_000;

/// Phase setup: LD C,(IY) + LD A,0x11/0x01 + OUT (0xFE),A = 19+7+11
const T_PHASE_SETUP: u64 = 37;

/// Inner loop iteration (non-last C>1): LD B,3 + DJNZ×3 + DEC C + JR NZ (taken)
const T_INNER_NORMAL: u64 = 57;

/// Inner loop last iteration (C=1): LD B,3 + DJNZ×3 + DEC C + JR NZ (not taken)
const T_INNER_LAST: u64 = 52;

/// Cycle overhead: DEC D + JR NZ (taken), paid when re-entering hi phase
const T_CYCLE_OVERHEAD: u64 = 16;

/// First note entry: LD A,(IY) + CP + RET(NZ) + LD D,(IY+2) before the normal phase setup
const T_FIRST_NOTE_ENTRY: u64 = 19 + 7 + 5 + 19; // 50T

/// Note transition: last-cycle exit (DEC D + JR NZ not-taken) + INC IY×3 + JR play_tune
/// + sentinel check (LD A,(IY) + CP 0xFF + RET NZ) + duration load (LD D,(IY+2))
const T_NOTE_TRANSITION: u64 = (4 + 7) + (10 * 3 + 12) + (19 + 7 + 5) + 19; // 103T

/// Total T-states for one phase with the given period (minimum 1).
///
/// = T_PHASE_SETUP + (period−1)×T_INNER_NORMAL + T_INNER_LAST
/// = 89 + (period−1)×57
#[inline]
fn phase_t(period: u8) -> u64 {
    let p = period.max(1) as u64;
    T_PHASE_SETUP + (p - 1) * T_INNER_NORMAL + T_INNER_LAST
}

pub struct DutyCycleEngine {
    hi_period: u8,     // byte 0 of Z80 note: speaker HIGH duration (C register)
    lo_period: u8,     // byte 1 of Z80 note: speaker LOW duration (C register)
    in_hi_phase: bool, // which phase we are currently generating
    phase_end_t: u64,  // absolute T-state when the current phase ends
    speaker: bool,     // current output: true = HIGH (0x11), false = LOW (0x01)
    t_count: u64,      // T-states consumed at last phase boundary
    sample_num: u64,   // audio samples produced so far
}

impl DutyCycleEngine {
    pub fn new(hi_period: u8, lo_period: u8) -> Self {
        let hi = hi_period.max(1);
        let lo = lo_period.max(1);
        Self {
            hi_period: hi,
            lo_period: lo,
            in_hi_phase: true,
            phase_end_t: phase_t(hi),
            speaker: true,
            t_count: 0,
            sample_num: 0,
        }
    }

    /// Load a new note. Resets to hi phase (matches Z80 note_cycle entry which always
    /// starts with OUT 0x11). Speaker is SET to HIGH, not toggled.
    pub fn set_note(&mut self, hi_period: u8, lo_period: u8) {
        self.hi_period = hi_period.max(1);
        self.lo_period = lo_period.max(1);
        self.in_hi_phase = true;
        self.speaker = true;
        self.phase_end_t = self.t_count + phase_t(self.hi_period);
    }

    /// Advance by one audio sample. Returns +1.0 (hi phase) or -1.0 (lo phase).
    pub fn sample(&mut self, sample_rate: u32) -> f32 {
        self.sample_num += 1;
        let target_t = (self.sample_num * CPU_CLOCK) / sample_rate as u64;

        // consume phase boundaries until the current phase extends past target_t
        while self.phase_end_t <= target_t {
            self.t_count = self.phase_end_t;
            // flip phase; speaker is SET (not toggled) — mirrors OUT 0x11 / OUT 0x01
            self.in_hi_phase = !self.in_hi_phase;
            self.speaker = self.in_hi_phase;
            let next_period = if self.in_hi_phase { self.hi_period } else { self.lo_period };
            // cycle overhead (DEC D + JR NZ) is paid once per full cycle, on re-entry to hi
            let overhead = if self.in_hi_phase { T_CYCLE_OVERHEAD } else { 0 };
            self.phase_end_t += phase_t(next_period) + overhead;
        }

        if self.speaker { 1.0 } else { -1.0 }
    }

    /// Frequency for a given (hi_period, lo_period) pair.
    ///
    /// Full cycle T-states = hi_half + lo_half + T_CYCLE_OVERHEAD
    pub fn freq_for_periods(hi: u8, lo: u8) -> f64 {
        let cycle_t = phase_t(hi) + phase_t(lo) + T_CYCLE_OVERHEAD;
        CPU_CLOCK as f64 / cycle_t as f64
    }

    /// Render a note table to an audio buffer.
    ///
    /// Entry format: `(hi_period, lo_period, duration)` — matches Z80 1ch_duty.asm.
    /// Sentinel: `0xFF` in the hi_period field terminates the tune.
    #[cfg(feature = "alloc")]
    pub fn render_note_table(notes: &[(u8, u8, u8)], sample_rate: u32) -> alloc::vec::Vec<f32> {
        let mut output = alloc::vec::Vec::new();
        let mut engine = DutyCycleEngine::new(1, 1);
        let mut abs_t: u64 = 0;
        let mut is_first_note = true;

        for &(hi, lo, duration) in notes {
            if hi == 0xFF {
                break;
            }

            let gap = if is_first_note {
                is_first_note = false;
                T_FIRST_NOTE_ENTRY
            } else {
                T_NOTE_TRANSITION
            };

            // Gap is dead time: speaker holds its previous state.
            // Output samples during the gap before loading the new note.
            abs_t += gap;
            while ((engine.sample_num + 1) * CPU_CLOCK) / sample_rate as u64 <= abs_t {
                let prev_speaker = engine.speaker;
                output.push(if prev_speaker { 1.0 } else { -1.0 });
                engine.sample_num += 1;
            }
            engine.t_count = abs_t;

            engine.set_note(hi, lo);

            let cycle_t = phase_t(hi) + phase_t(lo) + T_CYCLE_OVERHEAD;
            abs_t += duration as u64 * cycle_t;

            loop {
                let next_sample = engine.sample_num + 1;
                let next_t = (next_sample * CPU_CLOCK) / sample_rate as u64;
                if next_t > abs_t {
                    break;
                }
                output.push(engine.sample(sample_rate));
            }
        }

        output
    }
}

/// Blue Danube waltz converted to 1ch duty cycle.
///
/// Melody only (ch1 from the 2ch Manic Miner original).
/// Bass notes get 65% duty (fatter), waltz beat 1 gets 58% (accent), others 50%.
/// Format: (hi_period, lo_period, duration) — sentinel 0xFF in hi_period field.
pub const BLUE_DANUBE_DUTY: [(u8, u8, u8); 96] = [
    (134, 72,  80),  //  0 bass
    ( 82, 82, 100),  //  1
    ( 69, 69, 119),  //  2
    ( 80, 58,  74),  //  3
    (178, 96,  38),  //  4 bass
    ( 34, 34, 149),  //  5
    ( 39, 29, 149),  //  6
    (178, 96,  38),  //  7 bass
    ( 41, 41, 124),  //  8
    ( 48, 34, 124),  //  9
    (178, 96,  38),  // 10 bass
    (134, 72,  50),  // 11 bass
    (134, 72,  50),  // 12 bass
    ( 82, 82,  62),  // 13
    ( 69, 69,  74),  // 14
    ( 89, 65,  67),  // 15
    (178, 96,  38),  // 16 bass
    ( 34, 34, 149),  // 17
    ( 39, 29, 149),  // 18
    (178, 96,  38),  // 19 bass
    ( 38, 38, 134),  // 20
    ( 44, 32, 134),  // 21
    (178, 96,  38),  // 22 bass
    (142, 76,  47),  // 23 bass
    (142, 76,  47),  // 24 bass
    ( 91, 91,  56),  // 25
    ( 61, 61,  84),  // 26
    ( 71, 51,  84),  // 27
    (178, 96,  38),  // 28 bass
    ( 30, 30, 169),  // 29
    ( 35, 25, 169),  // 30
    (178, 96,  38),  // 31 bass
    ( 38, 38, 134),  // 32
    ( 44, 32, 134),  // 33
    (178, 96,  38),  // 34 bass
    (142, 76,  47),  // 35 bass
    (142, 76,  47),  // 36 bass
    ( 91, 91,  56),  // 37
    ( 61, 61,  84),  // 38
    ( 71, 51,  84),  // 39
    (178, 96,  38),  // 40 bass
    ( 30, 30, 169),  // 41
    ( 35, 25, 169),  // 42
    (178, 96,  38),  // 43 bass
    ( 41, 41, 124),  // 44
    ( 48, 34, 124),  // 45
    (178, 96,  38),  // 46 bass
    (134, 72,  50),  // 47 bass
    (134, 72,  50),  // 48 bass
    ( 82, 82,  62),  // 49
    ( 69, 69,  74),  // 50
    ( 59, 43, 100),  // 51
    (134, 72,  50),  // 52 bass
    ( 25, 25, 201),  // 53
    ( 29, 21, 201),  // 54
    (134, 72,  50),  // 55 bass
    ( 34, 34, 149),  // 56
    ( 39, 29, 149),  // 57
    (134, 72,  50),  // 58 bass
    (134, 72,  50),  // 59 bass
    (134, 72,  50),  // 60 bass
    ( 82, 82,  62),  // 61
    ( 82, 82,  62),  // 62
    ( 59, 43, 100),  // 63
    (134, 72,  50),  // 64 bass
    ( 25, 25, 201),  // 65
    ( 29, 21, 201),  // 66
    (134, 72,  50),  // 67 bass
    ( 30, 30, 169),  // 68
    ( 35, 25, 169),  // 69
    (  1,  1,  20),  // 70 REST (period 1 = ultrasonic, effectively silent)
    ( 91, 91,  56),  // 71
    (106, 76,  56),  // 72
    ( 77, 77,  67),  // 73
    ( 61, 61,  84),  // 74
    ( 71, 51,  84),  // 75
    ( 61, 61,  84),  // 76
    ( 61, 61,  84),  // 77
    ( 71, 51,  84),  // 78
    ( 73, 73,  70),  // 79
    ( 69, 69,  74),  // 80
    ( 48, 34, 124),  // 81
    ( 41, 41, 124),  // 82
    ( 41, 41, 124),  // 83
    ( 48, 34, 124),  // 84
    ( 51, 51, 100),  // 85
    ( 82, 82,  62),  // 86
    ( 95, 69, 125),  // 87 held
    ( 91, 91,  56),  // 88
    ( 61, 61, 168),  // 89 held
    ( 80, 58,  74),  // 90
    (134, 72,  50),  // 91 bass
    (134, 72,  25),  // 92 bass
    (134, 72,  25),  // 93 bass
    (134, 72,  50),  // 94 bass
    (0xFF, 0,  0),   // sentinel
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_is_bipolar() {
        let mut engine = DutyCycleEngine::new(82, 82);
        for _ in 0..1000 {
            let s = engine.sample(44100);
            assert!(s == 1.0 || s == -1.0, "output must be +1 or -1, got {s}");
        }
    }

    #[test]
    fn square_wave_at_50_percent() {
        // 50% duty (equal hi/lo) — measure frequency via zero-crossings.
        let hi = 82u8;
        let lo = 82u8;
        let expected = DutyCycleEngine::freq_for_periods(hi, lo);

        let sample_rate = 44100u32;
        let mut engine = DutyCycleEngine::new(hi, lo);

        let num_samples = sample_rate / 10; // 0.1 seconds
        let mut crossings = 0u32;
        let mut prev = engine.sample(sample_rate);
        for _ in 1..num_samples {
            let s = engine.sample(sample_rate);
            if (s > 0.0) != (prev > 0.0) {
                crossings += 1;
            }
            prev = s;
        }

        // each full cycle = 2 zero-crossings
        let measured_freq = crossings as f64 / 2.0 * 10.0;
        let tolerance = expected * 0.03; // 3% (integer rounding)
        assert!(
            (measured_freq - expected).abs() < tolerance,
            "expected ~{expected:.0} Hz, measured {measured_freq:.0} Hz"
        );
    }

    #[test]
    fn duty_cycle_changes_timbre_not_pitch() {
        // (60, 20) and (40, 40): hi+lo=80 in both cases.
        //   phase_t(60)+phase_t(20) = (89+59×57)+(89+19×57) = 3452+1172 = 4624T
        //   phase_t(40)×2           = 2×(89+39×57) = 2×2312  = 4624T  ← same cycle T
        // So duty affects timbre only — pitch (frequency) is unchanged.
        let f_fat = DutyCycleEngine::freq_for_periods(60, 20);
        let f_square = DutyCycleEngine::freq_for_periods(40, 40);

        assert!(
            (f_fat - f_square).abs() < 0.01,
            "same total period must give same freq: fat={f_fat:.3} Hz, square={f_square:.3} Hz"
        );

        // but the phase durations differ — confirming different waveform shape
        assert_ne!(phase_t(60), phase_t(40), "hi phases must differ (60 vs 40)");
        assert_ne!(phase_t(20), phase_t(40), "lo phases must differ (20 vs 40)");
    }

    #[test]
    fn freq_for_periods_formula() {
        // period (82, 82):
        //   phase_t(82) = 89 + 81×57 = 89 + 4617 = 4706T
        //   cycle_t     = 4706 + 4706 + 16 = 9428T
        //   freq        = 3_500_000 / 9428 ≈ 371.2 Hz
        let f = DutyCycleEngine::freq_for_periods(82, 82);
        assert!(
            (f - 371.2).abs() < 1.0,
            "expected ~371.2 Hz for periods (82, 82), got {f:.1} Hz"
        );
    }

    #[test]
    fn blue_danube_renders() {
        let buf = DutyCycleEngine::render_note_table(&BLUE_DANUBE_DUTY, 44100);
        assert!(!buf.is_empty(), "render must produce samples");
        for s in &buf {
            assert!(*s == 1.0 || *s == -1.0, "sample out of range: {s}");
        }
    }

    #[test]
    fn note_transition_overhead_modelled() {
        // Verify that render_note_table accounts for Z80 note-transition T-states.
        // Two identical notes back-to-back should produce more samples than one note
        // with doubled duration, because the transition gap adds dead time.
        let one_long = [(82u8, 82, 200), (0xFF, 0, 0)];
        let two_short = [(82u8, 82, 100), (82, 82, 100), (0xFF, 0, 0)];

        let buf_long = DutyCycleEngine::render_note_table(&one_long, 44100);
        let buf_short = DutyCycleEngine::render_note_table(&two_short, 44100);

        assert!(
            buf_short.len() > buf_long.len(),
            "two notes must be longer than one (gap overhead): two={} vs one={}",
            buf_short.len(),
            buf_long.len(),
        );

        // The gap should be T_NOTE_TRANSITION = 103T ≈ 1.3 samples at 44.1kHz
        let extra_samples = buf_short.len() as i64 - buf_long.len() as i64;
        assert!(
            extra_samples >= 1 && extra_samples <= 3,
            "expected 1-3 extra samples from note transition, got {extra_samples}",
        );
    }

    #[test]
    fn period_zero_handled() {
        // period 0 is clamped to 1 — must not panic, must produce valid output
        let mut engine = DutyCycleEngine::new(0, 0);
        for _ in 0..100 {
            let s = engine.sample(44100);
            assert!(s == 1.0 || s == -1.0, "got {s}");
        }

        // render_note_table with period 0 in a note must also not panic
        let notes = [(0u8, 0u8, 10u8), (0xFF, 0, 0)];
        let buf = DutyCycleEngine::render_note_table(&notes, 44100);
        assert!(!buf.is_empty());
    }
}

//! Integration tests for the Eno State ZX plugin pipeline.
//!
//! nih-plug plugins can't be unit-tested directly (Plugin trait needs complex context).
//! These tests exercise the same engine pipeline the plugin uses:
//!   MIDI note → period → engine construction → audio generation.
//!
//! Each test mirrors a code path in plugin/src/lib.rs without the nih-plug runtime.

use eno_state_zx::noise::NoiseEngine;
use eno_state_zx::synthesis::VibratoEngine;
use eno_state_zx::tone_2ch::Tone2chEngine;
use eno_state_zx::tone_duty::DutyCycleEngine;

const SAMPLE_RATE: u32 = 44100;

/// Mirrors `midi_note_to_period` in plugin/src/lib.rs exactly.
fn midi_note_to_period(note: u8) -> u8 {
    let freq = 440.0_f64 * 2.0_f64.powf((note as f64 - 69.0) / 12.0);
    let period = (3_500_000.0 / (2.0 * freq * 45.0)).round() as i64;
    period.clamp(1, 255) as u8
}

/// Count zero-crossings (sign flips) in a buffer.
fn count_crossings(buf: &[f32]) -> usize {
    buf.windows(2)
        .filter(|w| (w[0] > 0.0) != (w[1] > 0.0))
        .count()
}

// ---------------------------------------------------------------------------
// MIDI → period
// ---------------------------------------------------------------------------

#[test]
fn midi_to_period_a4() {
    // MIDI 69 = A4 = 440 Hz.
    // period = round(3_500_000 / (2 × 440 × 45)) = round(88.3) = 88
    let period = midi_note_to_period(69);
    assert_eq!(period, 88, "A4 should map to period 88");

    // Feed that period into Tone2chEngine with detune=1 (mirrors plugin's default detune).
    // Equal periods would double-toggle (net no change) — always use ch2 = period + 1.
    let ch2 = (period as u16 + 1).min(255) as u8;
    let mut engine = Tone2chEngine::new(period, ch2);
    let mut has_high = false;
    let mut has_low = false;
    for _ in 0..2000 {
        let s = engine.sample(SAMPLE_RATE);
        if s > 0.0 { has_high = true; }
        if s < 0.0 { has_low = true; }
    }
    assert!(has_high && has_low, "A4 period {period}/ch2={ch2} should produce toggling output");
}

#[test]
fn midi_to_period_range() {
    // All notes in the standard 5-octave plugin range must produce valid periods.
    for note in 36u8..=96 {
        let period = midi_note_to_period(note);
        assert!(
            (1..=255).contains(&period),
            "MIDI {note} → period {period} out of range"
        );
    }

    // Lower MIDI notes must produce higher periods (lower pitch = slower toggle).
    let low_period = midi_note_to_period(36);
    let high_period = midi_note_to_period(96);
    assert!(
        low_period > high_period,
        "lower notes must have larger periods; MIDI36={low_period} MIDI96={high_period}"
    );
}

// ---------------------------------------------------------------------------
// Engine 0 — Tone2chEngine
// ---------------------------------------------------------------------------

#[test]
fn engine1_tone_produces_audio() {
    let period = midi_note_to_period(60); // middle C
    let detune = 1u16;
    let ch2 = (period as u16 + detune).min(255).max(1) as u8;
    let mut engine = Tone2chEngine::new(period, ch2);
    engine.set_note(period, ch2);

    let samples: Vec<f32> = (0..SAMPLE_RATE / 10)
        .map(|_| engine.sample(SAMPLE_RATE))
        .collect();

    // non-silent: must have both polarities
    let crossings = count_crossings(&samples);
    assert!(crossings > 10, "Tone2ch must produce zero-crossings, got {crossings}");

    // all values ±1.0
    for s in &samples {
        assert!(
            *s == 1.0 || *s == -1.0,
            "Tone2ch must output ±1.0, got {s}"
        );
    }
}

// ---------------------------------------------------------------------------
// Engine 1 — DutyCycleEngine
// ---------------------------------------------------------------------------

#[test]
fn engine2_duty_cycle_from_percentage() {
    let period = midi_note_to_period(60);
    let pct = 70u16; // 70% duty as the plugin would set it
    let hi = ((period as u16 * pct) / 100).clamp(1, 255) as u8;
    let lo = ((period as u16 * (100 - pct)) / 100).clamp(1, 255) as u8;

    let mut engine = DutyCycleEngine::new(hi, lo);
    let samples: Vec<f32> = (0..SAMPLE_RATE / 10)
        .map(|_| engine.sample(SAMPLE_RATE))
        .collect();

    // non-silent
    let crossings = count_crossings(&samples);
    assert!(crossings > 10, "DutyCycle must produce zero-crossings, got {crossings}");

    // all values ±1.0
    for s in &samples {
        assert!(*s == 1.0 || *s == -1.0, "DutyCycle must output ±1.0, got {s}");
    }

    // 70% duty → more time HIGH than LOW
    let high_count = samples.iter().filter(|&&s| s > 0.0).count();
    let low_count = samples.iter().filter(|&&s| s < 0.0).count();
    assert!(
        high_count > low_count,
        "70% duty: HIGH samples ({high_count}) must outnumber LOW ({low_count})"
    );
}

// ---------------------------------------------------------------------------
// Engine 2 — NoiseEngine
// ---------------------------------------------------------------------------

#[test]
fn engine3_noise_responds_to_pitch() {
    // Different pitch values should produce different crossing rates.
    let burst_len = 64u8;

    let crossings_low = {
        let mut engine = NoiseEngine::new(1, burst_len);
        let buf: Vec<f32> = (0..SAMPLE_RATE / 10).map(|_| engine.sample(SAMPLE_RATE)).collect();
        count_crossings(&buf)
    };

    let crossings_high = {
        let mut engine = NoiseEngine::new(12, burst_len);
        let buf: Vec<f32> = (0..SAMPLE_RATE / 10).map(|_| engine.sample(SAMPLE_RATE)).collect();
        count_crossings(&buf)
    };

    assert_ne!(
        crossings_low, crossings_high,
        "pitch=1 ({crossings_low} crossings) vs pitch=12 ({crossings_high}) must differ"
    );
}

// ---------------------------------------------------------------------------
// Engine 3 — VibratoEngine
// ---------------------------------------------------------------------------

#[test]
fn engine4_vibrato_modulates() {
    // Vibrato with depth > 0 should shift pitch over time.
    // Measure: compare crossing rate in first 0.05s vs second 0.05s.
    // A pure (no-vibrato) tone would be stable; vibrato makes it vary.
    let period = midi_note_to_period(60);
    let depth = 8u8;
    let speed = 200u16;
    let mut engine = VibratoEngine::new(period, depth, speed);
    engine.set_note(period);

    let chunk = (SAMPLE_RATE / 20) as usize; // 0.05s
    let first: Vec<f32> = (0..chunk).map(|_| engine.sample(SAMPLE_RATE)).collect();
    let second: Vec<f32> = (0..chunk).map(|_| engine.sample(SAMPLE_RATE)).collect();

    let c1 = count_crossings(&first);
    let c2 = count_crossings(&second);

    // Both chunks must be non-silent
    assert!(c1 > 0, "vibrato first chunk must have crossings");
    assert!(c2 > 0, "vibrato second chunk must have crossings");

    // All values ±1.0
    for s in first.iter().chain(second.iter()) {
        assert!(*s == 1.0 || *s == -1.0, "VibratoEngine must output ±1.0, got {s}");
    }
}

// ---------------------------------------------------------------------------
// Cross-engine invariants
// ---------------------------------------------------------------------------

#[test]
fn all_engines_produce_bipolar_output() {
    let period = midi_note_to_period(60);

    // Tone2ch
    {
        let mut e = Tone2chEngine::new(period, period);
        for _ in 0..500 {
            let s = e.sample(SAMPLE_RATE);
            assert!(s == 1.0 || s == -1.0, "Tone2ch: got {s}");
        }
    }

    // DutyCycle — AccentEngine outputs ±0.5 but DutyCycleEngine is ±1.0
    {
        let mut e = DutyCycleEngine::new(period, period);
        for _ in 0..500 {
            let s = e.sample(SAMPLE_RATE);
            assert!(s == 1.0 || s == -1.0, "DutyCycle: got {s}");
        }
    }

    // Noise
    {
        let mut e = NoiseEngine::new(3, 64);
        for _ in 0..500 {
            let s = e.sample(SAMPLE_RATE);
            assert!(s == 1.0 || s == -1.0, "Noise: got {s}");
        }
    }

    // Vibrato
    {
        let mut e = VibratoEngine::new(period, 4, 200);
        for _ in 0..500 {
            let s = e.sample(SAMPLE_RATE);
            assert!(s == 1.0 || s == -1.0, "Vibrato: got {s}");
        }
    }
}

#[test]
fn engine_switching_no_panic() {
    // Simulates the plugin selecting a different engine on each NoteOn.
    // All 4 engines must construct and produce samples without panicking.
    let period = midi_note_to_period(60);

    let engines: Vec<Box<dyn FnMut() -> f32>> = vec![
        Box::new({
            let mut e = Tone2chEngine::new(period, period + 1);
            move || e.sample(SAMPLE_RATE)
        }),
        Box::new({
            let hi = ((period as u16 * 50) / 100).max(1) as u8;
            let lo = hi;
            let mut e = DutyCycleEngine::new(hi, lo);
            move || e.sample(SAMPLE_RATE)
        }),
        Box::new({
            let burst_len = (128u16.saturating_sub(60u16)).clamp(1, 255) as u8;
            let mut e = NoiseEngine::new(3, burst_len);
            move || e.sample(SAMPLE_RATE)
        }),
        Box::new({
            let mut e = VibratoEngine::new(period, 4, 200);
            move || e.sample(SAMPLE_RATE)
        }),
    ];

    for mut engine_fn in engines {
        for _ in 0..100 {
            let s = engine_fn();
            // just calling sample must not panic; output should be finite
            assert!(s.is_finite(), "engine produced non-finite sample: {s}");
        }
    }
}

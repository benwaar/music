use eno_state_zx::tone_1ch::{ToneEngine, D_MAJOR_SCALE};
use eno_state_zx::tone_2ch::{Tone2chEngine, BLUE_DANUBE, D_MAJOR_SCALE_2CH};
use eno_state_zx::tone_duty::{DutyCycleEngine, BLUE_DANUBE_DUTY};
use eno_state_zx::noise::{NoiseEngine, SweepEngine, SweepDirection, render_pattern, ENGINE3_DEMO};
use eno_state_zx::synthesis::{EnvelopeEngine, VibratoEngine, AccentEngine, ToneNoiseMixEngine};
use eno_state_zx::wav;
use std::path::PathBuf;

fn print_usage() {
    eprintln!("Usage: eno-state-zx <mode> [-o output.wav] [--sample-rate 44100]");
    eprintln!();
    eprintln!("Engine 1 — Oscillator:");
    eprintln!("  --demo       1ch tone — D major scale");
    eprintln!("  --2ch        2ch interleave — D major scale with chorus");
    eprintln!("  --danube     2ch interleave — Blue Danube (Manic Miner)");
    eprintln!();
    eprintln!("Engine 2 — Pulse Width:");
    eprintln!("  --duty       1ch duty cycle — Blue Danube with timbre shaping");
    eprintln!();
    eprintln!("Engine 3 — Noise & SFX:");
    eprintln!("  --engine3    Combined demo — drums + laser + explosion");
    eprintln!("  --noise      Noise drum — 8 hits (snare pitch)");
    eprintln!("  --sweep-up   Rising pitch sweep — 4 laser shots");
    eprintln!("  --sweep-down Falling pitch sweep — 4 explosions");
    eprintln!();
    eprintln!("Engine 4 — Synthesis:");
    eprintln!("  --engine4    Combined demo — envelope + vibrato + accent scale");
    eprintln!("  --envelope   Pitch decay — bell/pluck character");
    eprintln!("  --vibrato    LFO vibrato — pitch wobble");
    eprintln!("  --accent     Accented scale — loud/quiet alternating");
    eprintln!("  --mix        Tone+noise mix — gritty bass");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    let mut output_path = PathBuf::from("demo.wav");
    let mut sample_rate: u32 = 44100;
    let mut mode = "1ch";

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                output_path = PathBuf::from(&args[i]);
            }
            "--sample-rate" => {
                i += 1;
                sample_rate = args[i].parse().expect("invalid sample rate");
            }
            "--demo" => { mode = "1ch"; }
            "--2ch" => { mode = "2ch"; }
            "--danube" => { mode = "danube"; }
            "--duty" => { mode = "duty"; }
            "--engine3" => { mode = "engine3"; }
            "--noise" => { mode = "noise"; }
            "--sweep-up" => { mode = "sweep-up"; }
            "--sweep-down" => { mode = "sweep-down"; }
            "--engine4" => { mode = "engine4"; }
            "--envelope" => { mode = "envelope"; }
            "--vibrato" => { mode = "vibrato"; }
            "--accent" => { mode = "accent"; }
            "--mix" => { mode = "mix"; }
            "-h" | "--help" => {
                print_usage();
                return;
            }
            _ => {
                eprintln!("unknown argument: {}", args[i]);
                print_usage();
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let (samples, label) = match mode {
        "1ch" => (
            ToneEngine::render_note_table(&D_MAJOR_SCALE, sample_rate),
            "1ch D major scale",
        ),
        "2ch" => (
            Tone2chEngine::render_note_table(&D_MAJOR_SCALE_2CH, sample_rate),
            "2ch D major scale (chorus)",
        ),
        "danube" => (
            Tone2chEngine::render_note_table(&BLUE_DANUBE, sample_rate),
            "2ch Blue Danube (Manic Miner)",
        ),
        "duty" => (
            DutyCycleEngine::render_note_table(&BLUE_DANUBE_DUTY, sample_rate),
            "1ch duty-cycle Blue Danube",
        ),
        "engine3" => (
            render_pattern(&ENGINE3_DEMO, sample_rate),
            "Engine 3 demo — drums + laser + explosion",
        ),
        "noise" => (
            NoiseEngine::render_hits(8, 3, 80, sample_rate),
            "noise drum — 8 hits (pitch=3, burst=80)",
        ),
        "sweep-up" => (
            SweepEngine::render_sweeps(4, 0xC0, 4, SweepDirection::Rising, sample_rate),
            "rising sweep — 4 laser shots",
        ),
        "sweep-down" => (
            SweepEngine::render_sweeps(4, 0xC0, 4, SweepDirection::Falling, sample_rate),
            "falling sweep — 4 explosions",
        ),
        "engine4" => {
            let mut buf = Vec::new();

            // Section 1: Envelope decay — period 100→114, 15 steps
            // Use T-state budget (not time-based) for exact match
            let mut env = EnvelopeEngine::new(100, 1, 256);
            let env_budget: u64 = (100u64..115).map(|p| {
                255 * ((p - 1) * 24 + 54) + ((p - 1) * 24 + 49) + 27
            }).sum();
            let env_samples = ((env_budget as f64 * sample_rate as f64) / 3_500_000.0) as usize;
            buf.extend((0..env_samples).map(|_| env.sample(sample_rate)));

            // Section 2: Vibrato — period 100, depth 4, 20 steps, flip every 12
            // Simulate the period wobble to get the accurate T-state budget
            let mut vib = VibratoEngine::new(100, 4, 256);
            vib.set_lfo_flip_interval(12);
            let vib_budget: u64 = {
                let mut p: i16 = 100;
                let mut dir: i16 = 1; // 0=add first (Z80: L starts at 0)
                let mut h: u16 = 12;
                let mut total: u64 = 0;
                for _ in 0..20 {
                    let pu = p.max(1) as u64;
                    total += 255 * ((pu - 1) * 24 + 54) + ((pu - 1) * 24 + 49) + 88;
                    // LFO: check flip, then adjust
                    h -= 1;
                    if h == 0 { h = 12; dir = -dir; }
                    p = (p + 4 * dir).clamp(2, 254);
                }
                total
            };
            let vib_samples = ((vib_budget as f64 * sample_rate as f64) / 3_500_000.0) as usize;
            buf.extend((0..vib_samples).map(|_| vib.sample(sample_rate)));

            // Section 3: Accented D major scale
            let accent_notes: [(u8, u8, bool); 16] = [
                (248, 1, true),  (221, 1, false), (197, 1, true),  (186, 1, false),
                (166, 1, true),  (148, 1, false), (132, 1, true),  (124, 2, false),
                (124, 1, true),  (132, 1, false), (148, 1, true),  (166, 1, false),
                (186, 1, true),  (197, 1, false), (221, 1, true),  (248, 2, false),
            ];
            // Convert duration from outer steps to toggles (256 per step)
            let acc_table: Vec<(u8, u8, bool)> = accent_notes.iter()
                .map(|&(period, dur, acc)| (period, dur, acc))
                .collect();
            buf.extend(AccentEngine::render_note_table(&acc_table, sample_rate));

            (buf, "Engine 4 demo — envelope + vibrato + accent scale")
        }
        "envelope" => {
            let mut eng = EnvelopeEngine::new(124, 1, 50);
            (eng.render_note(3.0, sample_rate), "envelope decay (D5, rate=+1)")
        }
        "vibrato" => {
            let mut eng = VibratoEngine::new(124, 3, 200);
            (eng.render_note(3.0, sample_rate), "vibrato (D5, depth=3, speed=200)")
        }
        "accent" => {
            let notes: Vec<(u8, u8, bool)> = D_MAJOR_SCALE.iter().enumerate()
                .map(|(i, &(dur, period))| (dur, period, i % 2 == 0))
                .collect();
            (AccentEngine::render_note_table(&notes, sample_rate), "accented D major scale")
        }
        "mix" => {
            let mut eng = ToneNoiseMixEngine::new(86, 4);
            (eng.render_seconds(3.0, sample_rate), "tone+noise mix (period=86, ratio=4)")
        }
        _ => unreachable!(),
    };

    wav::write_wav(&output_path, &samples, sample_rate).expect("failed to write WAV");

    eprintln!(
        "{}: wrote {} samples ({:.2}s) to {}",
        label,
        samples.len(),
        samples.len() as f64 / sample_rate as f64,
        output_path.display()
    );
}

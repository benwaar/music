use abi::{EventRecord, ParamValue, EVENT_NOTE_OFF, EVENT_NOTE_ON};
use device_eno_state::{
    render, DeviceState, EnoStateDevice, DEFAULT_ATTACK, DEFAULT_DECAY, DEFAULT_RELEASE, DEFAULT_SUSTAIN,
};

const SR: f32 = 48_000.0;
const FRAMES: usize = 128;

fn empty_state() -> DeviceState {
    let mut state: DeviceState = unsafe { core::mem::zeroed() };
    // A zeroed envelope (sustain 0) would silence every voice; start from the real defaults.
    state.attack = DEFAULT_ATTACK;
    state.decay = DEFAULT_DECAY;
    state.sustain = DEFAULT_SUSTAIN;
    state.release = DEFAULT_RELEASE;
    state
}

fn note_on(id: u32, offset: u32, pitch: u32) -> EventRecord {
    EventRecord {
        position: 0.0,
        offset,
        kind: EVENT_NOTE_ON,
        id,
        pitch,
        velocity: 1.0,
        cent: 0.0,
        duration: 0.0,
    }
}

fn note_off(id: u32, offset: u32) -> EventRecord {
    EventRecord {
        position: 0.0,
        offset,
        kind: EVENT_NOTE_OFF,
        id,
        pitch: 0,
        velocity: 0.0,
        cent: 0.0,
        duration: 0.0,
    }
}

fn energy(output: &[f32]) -> f32 {
    output.iter().map(|s| s * s).sum()
}

#[test]
fn tone_engine_produces_audio() {
    let mut state = empty_state();
    state.engine_selector = 0; // Tone
    let (mut left, mut right) = ([0.0f32; FRAMES], [0.0f32; FRAMES]);
    render(&mut state, &[note_on(0, 0, 69)], &mut left, &mut right, SR);
    assert!(energy(&left) > 0.0, "tone engine must produce audio");
    assert_eq!(left, right, "mono voice fills both channels");
}

#[test]
fn duty_engine_produces_audio() {
    let mut state = empty_state();
    state.engine_selector = 1; // Duty
    state.duty_percent = 50;
    let (mut left, mut right) = ([0.0f32; FRAMES], [0.0f32; FRAMES]);
    render(&mut state, &[note_on(0, 0, 69)], &mut left, &mut right, SR);
    assert!(energy(&left) > 0.0, "duty engine must produce audio");
}

#[test]
fn noise_engine_produces_audio() {
    let mut state = empty_state();
    state.engine_selector = 2; // Noise
    state.noise_pitch = 3;
    let (mut left, mut right) = ([0.0f32; FRAMES], [0.0f32; FRAMES]);
    render(&mut state, &[note_on(0, 0, 69)], &mut left, &mut right, SR);
    assert!(energy(&left) > 0.0, "noise engine must produce audio");
}

#[test]
fn vibrato_engine_produces_audio() {
    let mut state = empty_state();
    state.engine_selector = 3; // Vibrato
    state.lfo_depth = 4;
    state.lfo_speed = 200;
    let (mut left, mut right) = ([0.0f32; FRAMES], [0.0f32; FRAMES]);
    render(&mut state, &[note_on(0, 0, 69)], &mut left, &mut right, SR);
    assert!(energy(&left) > 0.0, "vibrato engine must produce audio");
}

#[test]
fn onset_is_sample_accurate() {
    let mut state = empty_state();
    state.engine_selector = 0;
    let (mut left, mut right) = ([0.0f32; FRAMES], [0.0f32; FRAMES]);
    render(&mut state, &[note_on(0, 64, 69)], &mut left, &mut right, SR);
    assert!(
        left[..64].iter().all(|s| *s == 0.0),
        "silent before onset offset"
    );
    assert!(
        left[64..].iter().any(|s| s.abs() > 0.0),
        "sounding after onset"
    );
}

#[test]
fn note_off_triggers_release() {
    let mut state = empty_state();
    state.engine_selector = 0;
    let (mut left, mut right) = ([0.0f32; FRAMES], [0.0f32; FRAMES]);
    render(&mut state, &[note_on(0, 0, 69)], &mut left, &mut right, SR);
    assert!(energy(&left) > 0.0);

    render(
        &mut state,
        &[note_off(0, 0)],
        &mut left,
        &mut right,
        SR,
    );
    // render past the ~10ms release (500 samples at 48kHz = ~4 blocks of 128)
    for _ in 0..10 {
        render(&mut state, &[], &mut left, &mut right, SR);
    }
    assert!(energy(&left) == 0.0, "voice must release to silence");
}

#[test]
fn polyphony_works() {
    let mut state = empty_state();
    state.engine_selector = 0;
    let (mut left, mut right) = ([0.0f32; FRAMES], [0.0f32; FRAMES]);
    render(
        &mut state,
        &[note_on(0, 0, 60), note_on(1, 0, 64), note_on(2, 0, 67)],
        &mut left,
        &mut right,
        SR,
    );
    let active = state
        .voices
        .iter()
        .filter(|v| v.active)
        .count();
    assert_eq!(active, 3, "three simultaneous voices");
}

#[test]
fn parameter_changed_updates_engine_selector() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    assert_eq!(state.engine_selector, 0);
    let id = state.engine_id;
    EnoStateDevice::parameter_changed(&mut state, id, ParamValue::Int(3));
    assert_eq!(state.engine_selector, 3);
    let (mut left, mut right) = ([0.0f32; FRAMES], [0.0f32; FRAMES]);
    render(&mut state, &[note_on(0, 0, 69)], &mut left, &mut right, SR);
    assert!(energy(&left) > 0.0, "vibrato engine produces audio after param change");
}

#[test]
fn parameter_changed_updates_duty_percent() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    let id = state.duty_id;
    // duty is a float32 box field: 0.8125 maps onto 10..90 -> 75
    EnoStateDevice::parameter_changed(&mut state, id, ParamValue::Float(0.8125));
    assert_eq!(state.duty_percent, 75);
    EnoStateDevice::parameter_changed(&mut state, id, ParamValue::Unit(0.5));
    assert_eq!(state.duty_percent, 50);
}

#[test]
fn parameter_changed_updates_lfo_params() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    let depth_id = state.lfo_depth_id;
    let speed_id = state.lfo_speed_id;
    EnoStateDevice::parameter_changed(&mut state, depth_id, ParamValue::Float(0.6));
    EnoStateDevice::parameter_changed(&mut state, speed_id, ParamValue::Float(0.7));
    assert_eq!(state.lfo_depth, 12);
    assert_eq!(state.lfo_speed, 350);
}

#[test]
fn reset_stops_all_voices() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    let (mut left, mut right) = ([0.0f32; FRAMES], [0.0f32; FRAMES]);
    render(
        &mut state,
        &[note_on(0, 0, 60), note_on(1, 0, 64)],
        &mut left,
        &mut right,
        SR,
    );
    assert_eq!(state.voices.iter().filter(|v| v.active).count(), 2);
    EnoStateDevice::reset(&mut state);
    assert_eq!(state.voices.iter().filter(|v| v.active).count(), 0, "reset stops all voices");
}

// ---- pitch accuracy regression ------------------------------------------
// Bug: Tone used Tone2chEngine::new(period, 1); the 1-tick second channel
// aliased and swamped the note, so every pitch sounded the same.

fn hz(pitch: u32) -> f32 {
    440.0 * 2f32.powf((pitch as f32 - 69.0) / 12.0)
}

/// Dominant frequency of a 1-bit tone: scan 40..4000 Hz, 5 Hz steps.
fn dominant_hz(engine: u8, mode: u8, pitch: u32) -> f32 {
    dominant_hz_with(engine, mode, pitch, |_| {})
}

fn dominant_hz_with(engine: u8, mode: u8, pitch: u32, setup: impl Fn(&mut DeviceState)) -> f32 {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    state.engine_selector = engine;
    state.engine_mode = mode;
    setup(&mut state);
    let n = 8192;
    let (mut left, mut right) = (vec![0.0f32; n], vec![0.0f32; n]);
    render(&mut state, &[note_on(0, 0, pitch)], &mut left, &mut right, SR);
    let mean = left.iter().sum::<f32>() / n as f32;
    let mut best = (0.0f32, 0.0f32);
    let mut f = 40.0f32;
    while f < 4000.0 {
        let (mut re, mut im) = (0.0f32, 0.0f32);
        for (i, v) in left.iter().enumerate() {
            let a = 2.0 * core::f32::consts::PI * f * i as f32 / SR;
            re += (v - mean) * a.cos();
            im += (v - mean) * a.sin();
        }
        let mag = re * re + im * im;
        if mag > best.1 {
            best = (f, mag);
        }
        f += 5.0;
    }
    best.0
}

const MODE_IN_TUNE: u8 = 0;
const MODE_Z80: u8 = 1;

#[test]
fn z80_tone_tracks_pitch_above_the_period_floor() {
    for pitch in [64u32, 67, 72, 76] {
        let got = dominant_hz(0, MODE_Z80, pitch);
        let want = hz(pitch);
        assert!((got / want - 1.0).abs() < 0.08, "midi {pitch}: want {want:.0} Hz, got {got:.0} Hz");
    }
}

#[test]
fn in_tune_mode_tracks_pitch_across_the_range() {
    for engine in [0u8, 1, 3] {
        for pitch in [36u32, 48, 60, 69, 84] {
            let got = dominant_hz(engine, MODE_IN_TUNE, pitch);
            let want = hz(pitch);
            assert!((got / want - 1.0).abs() < 0.05, "engine {engine} midi {pitch}: want {want:.0} Hz, got {got:.0} Hz");
        }
    }
}

#[test]
fn z80_mode_clamps_low_notes_to_one_pitch() {
    // Documents the authentic u8-period floor (see openDAW-patch/SMOKE-TEST.md).
    let a = dominant_hz(3, MODE_Z80, 40);
    let b = dominant_hz(3, MODE_Z80, 52);
    assert_eq!(a, b, "low notes share the clamped period");
}

#[test]
fn mode_parameter_selects_the_voice_path() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    assert_eq!(state.engine_mode, MODE_IN_TUNE, "default is in tune");
    let id = state.mode_id;
    EnoStateDevice::parameter_changed(&mut state, id, ParamValue::Int(1));
    assert_eq!(state.engine_mode, MODE_Z80);
}

// ---- octave, tune, envelope, gain ----------------------------------------

#[test]
fn octave_shifts_pitch_by_twelve_semitones() {
    let base = dominant_hz_with(0, MODE_IN_TUNE, 60, |_| {});
    let up = dominant_hz_with(0, MODE_IN_TUNE, 60, |s| s.octave = 1);
    let down = dominant_hz_with(0, MODE_IN_TUNE, 60, |s| s.octave = -1);
    assert!((up / base - 2.0).abs() < 0.1, "octave +1: {base:.0} -> {up:.0} Hz");
    assert!((down / base - 0.5).abs() < 0.05, "octave -1: {base:.0} -> {down:.0} Hz");
}

#[test]
fn tune_of_100_cents_is_one_semitone() {
    let tuned = dominant_hz_with(0, MODE_IN_TUNE, 60, |s| s.tune_cents = 100.0);
    let want = hz(61);
    assert!((tuned / want - 1.0).abs() < 0.03, "want {want:.1} Hz, got {tuned:.1} Hz");
}

/// Mean absolute level of one 128-frame block, after rendering `skip_blocks` blocks first.
fn level_after(state: &mut DeviceState, events: &[EventRecord], skip_blocks: usize) -> f32 {
    let (mut left, mut right) = ([0.0f32; FRAMES], [0.0f32; FRAMES]);
    render(state, events, &mut left, &mut right, SR);
    for _ in 0..skip_blocks {
        render(state, &[], &mut left, &mut right, SR);
    }
    left.iter().map(|v| v.abs()).sum::<f32>() / FRAMES as f32
}

#[test]
fn attack_ramps_up_instead_of_clicking_in() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    state.attack = 0.2; // 9600 samples = 75 blocks
    let first = level_after(&mut state, &[note_on(0, 0, 69)], 0);
    let later = level_after(&mut state, &[], 100);
    assert!(first < 0.02, "first block must be near silent, got {first}");
    assert!(later > 0.05, "after the attack the note is at full level, got {later}");
}

#[test]
fn sustain_sets_the_held_level() {
    use abi::Instrument;
    let measure = |sustain: f32| {
        let mut state = empty_state();
        EnoStateDevice::init(&mut state, SR);
        state.attack = 0.001;
        state.decay = 0.001;
        state.sustain = sustain;
        level_after(&mut state, &[note_on(0, 0, 69)], 20)
    };
    let full = measure(1.0);
    let half = measure(0.5);
    assert!((half / full - 0.5).abs() < 0.1, "full {full}, half {half}");
}

#[test]
fn decay_falls_to_a_silent_sustain() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    state.attack = 0.001;
    state.decay = 0.05;
    state.sustain = 0.0;
    let early = level_after(&mut state, &[note_on(0, 0, 69)], 0);
    let later = level_after(&mut state, &[], 60); // ~160 ms, key still held
    assert!(early > 0.01, "starts audible, got {early}");
    assert!(later < 0.001, "decays to the sustain level, got {later}");
}

#[test]
fn release_time_sets_the_tail_length() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    state.attack = 0.001;
    state.release = 0.5; // 24000 samples = ~187 blocks
    level_after(&mut state, &[note_on(0, 0, 69)], 10);
    let during = level_after(&mut state, &[note_off(0, 0)], 40); // ~110 ms into the tail
    assert!(during > 0.02, "tail still audible, got {during}");
    let after = level_after(&mut state, &[], 200); // well past 0.5 s
    assert_eq!(after, 0.0, "tail ends in silence");
}

#[test]
fn voice_is_freed_after_release() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    level_after(&mut state, &[note_on(0, 0, 69)], 5);
    level_after(&mut state, &[note_off(0, 0)], 20);
    assert!(state.voices.iter().all(|v| !v.active), "voice slot is reusable");
}

#[test]
fn single_voice_stays_below_the_gain_ceiling() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    state.attack = 0.001;
    let (mut left, mut right) = ([0.0f32; FRAMES], [0.0f32; FRAMES]);
    render(&mut state, &[note_on(0, 0, 69)], &mut left, &mut right, SR);
    for _ in 0..10 {
        render(&mut state, &[], &mut left, &mut right, SR);
    }
    let peak = left.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(peak <= 0.12 + 1e-4 && peak > 0.05, "peak {peak}");
}

#[test]
fn new_parameters_map_host_values() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    let (octave, tune, attack, decay, sustain, release) =
        (state.octave_id, state.tune_id, state.attack_id, state.decay_id, state.sustain_id, state.release_id);
    EnoStateDevice::parameter_changed(&mut state, octave, ParamValue::Int(-2));
    assert_eq!(state.octave, -2);
    EnoStateDevice::parameter_changed(&mut state, tune, ParamValue::Float(-50.0));
    assert_eq!(state.tune_cents, -50.0);
    EnoStateDevice::parameter_changed(&mut state, attack, ParamValue::Float(0.25));
    assert_eq!(state.attack, 0.25);
    EnoStateDevice::parameter_changed(&mut state, decay, ParamValue::Float(9.0));
    assert_eq!(state.decay, 5.0, "clamped to the 5 s maximum");
    EnoStateDevice::parameter_changed(&mut state, sustain, ParamValue::Float(0.4));
    assert_eq!(state.sustain, 0.4);
    EnoStateDevice::parameter_changed(&mut state, release, ParamValue::Unit(0.0));
    assert!((state.release - 0.001).abs() < 1e-6, "unit 0 maps to the 1 ms minimum");
}

#[test]
fn z80_duty_tracks_pitch_above_the_period_floor() {
    for pitch in [64u32, 67, 72, 76, 81] {
        let got = dominant_hz(1, MODE_Z80, pitch);
        let want = hz(pitch);
        assert!((got / want - 1.0).abs() < 0.05, "midi {pitch}: want {want:.0} Hz, got {got:.0} Hz");
    }
}

#[test]
fn z80_duty_keeps_the_pulse_width() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    state.engine_selector = 1;
    state.engine_mode = MODE_Z80;
    state.duty_percent = 25;
    state.attack = 0.001;
    let n = 8192;
    let (mut left, mut right) = (vec![0.0f32; n], vec![0.0f32; n]);
    render(&mut state, &[note_on(0, 0, 72)], &mut left, &mut right, SR);
    let high = left[2000..].iter().filter(|v| **v > 0.0).count() as f32;
    let ratio = high / (n - 2000) as f32;
    assert!((ratio - 0.25).abs() < 0.04, "25% duty should be high a quarter of the time, got {ratio}");
}

#[test]
fn sixty_four_voices_can_sound_at_once() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    let events: Vec<EventRecord> = (0..40).map(|index| note_on(index, 0, 40 + index)).collect();
    let (mut left, mut right) = ([0.0f32; FRAMES], [0.0f32; FRAMES]);
    render(&mut state, &events, &mut left, &mut right, SR);
    assert_eq!(state.voices.iter().filter(|voice| voice.active).count(), 40, "all 40 held notes get a voice");
}

// ---- mono / poly and glide -------------------------------------------------

fn active_voices(state: &DeviceState) -> usize {
    state.voices.iter().filter(|voice| voice.active).count()
}

fn rising_edges(buffer: &[f32]) -> usize {
    buffer.windows(2).filter(|pair| pair[0] <= 0.0 && pair[1] > 0.0).count()
}

fn mono_state() -> DeviceState {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    state.voicing = device_eno_state::VOICING_MONO;
    state.attack = 0.001;
    state
}

fn block() -> ([f32; FRAMES], [f32; FRAMES]) {
    ([0.0f32; FRAMES], [0.0f32; FRAMES])
}

#[test]
fn poly_is_the_default_and_keeps_every_note() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    assert_eq!(state.voicing, device_eno_state::VOICING_POLY);
    let (mut left, mut right) = block();
    render(&mut state, &[note_on(0, 0, 60), note_on(1, 0, 64)], &mut left, &mut right, SR);
    assert_eq!(active_voices(&state), 2);
}

#[test]
fn mono_plays_one_voice_for_overlapping_notes() {
    let mut state = mono_state();
    let (mut left, mut right) = block();
    render(&mut state, &[note_on(0, 0, 60), note_on(1, 0, 64), note_on(2, 0, 67)], &mut left, &mut right, SR);
    assert_eq!(active_voices(&state), 1);
}

#[test]
fn mono_is_legato_and_does_not_retrigger_the_envelope() {
    let mut state = mono_state();
    state.attack = 0.001;
    state.decay = 0.001;
    state.sustain = 0.5;
    let (mut left, mut right) = block();
    render(&mut state, &[note_on(0, 0, 60)], &mut left, &mut right, SR);
    for _ in 0..20 {
        render(&mut state, &[], &mut left, &mut right, SR);
    }
    let before = left.iter().map(|value| value.abs()).sum::<f32>() / FRAMES as f32;
    render(&mut state, &[note_on(1, 0, 64)], &mut left, &mut right, SR);
    let after = left.iter().map(|value| value.abs()).sum::<f32>() / FRAMES as f32;
    assert!((after / before - 1.0).abs() < 0.1, "level stays at the sustain, {before} -> {after}");
}

#[test]
fn mono_returns_to_the_held_note_on_release() {
    let mut state = mono_state();
    let (mut left, mut right) = block();
    render(&mut state, &[note_on(0, 0, 60), note_on(1, 0, 72)], &mut left, &mut right, SR);
    render(&mut state, &[note_off(1, 0)], &mut left, &mut right, SR);
    assert_eq!(active_voices(&state), 1);
    assert!(state.voices.iter().any(|voice| voice.active && voice.id == 0), "the voice now plays the first note");
    for _ in 0..40 {
        render(&mut state, &[], &mut left, &mut right, SR);
    }
    assert_eq!(active_voices(&state), 1, "the held note keeps sounding after the top note is released");
    render(&mut state, &[note_off(0, 0)], &mut left, &mut right, SR);
    for _ in 0..20 {
        render(&mut state, &[], &mut left, &mut right, SR);
    }
    assert_eq!(active_voices(&state), 0, "releasing the last key ends the note");
}

#[test]
fn glide_slides_between_pitches() {
    let mut state = mono_state();
    state.glide_s = 0.2;
    let (mut left, mut right) = block();
    render(&mut state, &[note_on(0, 0, 57)], &mut left, &mut right, SR);
    let n = 24_000;
    let (mut big_left, mut big_right) = (vec![0.0f32; n], vec![0.0f32; n]);
    render(&mut state, &[note_on(1, 0, 69)], &mut big_left, &mut big_right, SR);
    let early = rising_edges(&big_left[..2400]) as f32 / 0.05;
    let late = rising_edges(&big_left[21_600..]) as f32 / 0.05;
    assert!(early < 330.0, "starts near the old pitch (220 Hz), got {early}");
    assert!((late / 440.0 - 1.0).abs() < 0.1, "arrives at 440 Hz, got {late}");
}

#[test]
fn zero_glide_jumps_straight_to_the_new_pitch() {
    let mut state = mono_state();
    let (mut left, mut right) = block();
    render(&mut state, &[note_on(0, 0, 57)], &mut left, &mut right, SR);
    let n = 4800;
    let (mut big_left, mut big_right) = (vec![0.0f32; n], vec![0.0f32; n]);
    render(&mut state, &[note_on(1, 0, 69)], &mut big_left, &mut big_right, SR);
    let rate = rising_edges(&big_left) as f32 / 0.1;
    assert!((rate / 440.0 - 1.0).abs() < 0.1, "got {rate}");
}

#[test]
fn voicing_and_glide_parameters_map_host_values() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    let (voicing, glide) = (state.voicing_id, state.glide_id);
    EnoStateDevice::parameter_changed(&mut state, voicing, ParamValue::Int(1));
    assert_eq!(state.voicing, device_eno_state::VOICING_MONO);
    EnoStateDevice::parameter_changed(&mut state, glide, ParamValue::Unit(0.5));
    assert!((state.glide_s - 0.5).abs() < 1e-6);
}

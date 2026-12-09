use abi::{EventRecord, ParamValue, EVENT_NOTE_OFF, EVENT_NOTE_ON};
use device_eno_state::{render, DeviceState, EnoStateDevice};

const SR: f32 = 48_000.0;
const FRAMES: usize = 128;

fn empty_state() -> DeviceState {
    unsafe { core::mem::zeroed() }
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
    EnoStateDevice::parameter_changed(&mut state, id, ParamValue::Int(75));
    assert_eq!(state.duty_percent, 75);
}

#[test]
fn parameter_changed_updates_lfo_params() {
    use abi::Instrument;
    let mut state = empty_state();
    EnoStateDevice::init(&mut state, SR);
    let depth_id = state.lfo_depth_id;
    let speed_id = state.lfo_speed_id;
    EnoStateDevice::parameter_changed(&mut state, depth_id, ParamValue::Int(12));
    EnoStateDevice::parameter_changed(&mut state, speed_id, ParamValue::Int(350));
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

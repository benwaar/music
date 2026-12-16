//! Eno State ZX — ZX Spectrum 1-bit beeper synth as an openDAW device.
//!
//! Wraps the `eno_state_zx` engines behind the openDAW `abi::Instrument` trait.
//! Engine selector param switches between: Tone (2ch interleave), Duty (pulse width),
//! Noise (PRNG percussion), Vibrato (LFO pitch modulation).
//!
//! Each voice runs one engine instance. The engine type is set per-voice at note-on
//! from the current selector value — voices already sounding keep their engine.
//!
//! Parameters are bound to the host via `bind_parameter` in `init` and updated
//! through `parameter_changed`. Field-key paths are the box schema keys.

#![cfg_attr(target_family = "wasm", no_std)]

#[cfg(target_family = "wasm")]
use core::panic::PanicInfo;
use abi::{float_value, int_value, unit_value, Block, EventRecord, ParamValue, Ports, EVENT_NOTE_ON};
use dsp::adsr::Adsr;
use math::value_mapping::{Exponential, Linear, LinearInteger, ValueMapping};

#[cfg(target_family = "wasm")]
#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    abi::panic_to_host(info)
}

const MAX_VOICES: usize = 64;
const VOICE_GAIN: f32 = 0.12; // level matched to Vaporisateur for one voice
const CPU_CLOCK: f64 = 3_500_000.0;
const T_PER_TICK: f64 = 24.0;
const T_TOGGLE_OVERHEAD: f64 = 57.0;

// Box schema field-key paths (stable keys for the host to bind)
const ENGINE_FIELD: [u16; 1] = [10];
const DUTY_FIELD: [u16; 1] = [11];
const NOISE_PITCH_FIELD: [u16; 1] = [12];
const LFO_DEPTH_FIELD: [u16; 1] = [13];
const LFO_SPEED_FIELD: [u16; 1] = [14];
const MODE_FIELD: [u16; 1] = [15];
const OCTAVE_FIELD: [u16; 1] = [16];
const TUNE_FIELD: [u16; 1] = [17];
const ATTACK_FIELD: [u16; 1] = [18];
const DECAY_FIELD: [u16; 1] = [19];
const SUSTAIN_FIELD: [u16; 1] = [20];
const RELEASE_FIELD: [u16; 1] = [21];
const VOICING_FIELD: [u16; 1] = [22];
const GLIDE_FIELD: [u16; 1] = [23];

// Value mappings for each parameter (uniform 0..1 → real value).
// `engine` is an int32 box field (arrives as Int); the other four are float32 box
// fields (arrive as Float/Unit) so they are read as unit 0..1 then mapped here.
const ENGINE_MAPPING: LinearInteger = LinearInteger { min: 0, max: 3 };
const MODE_MAPPING: LinearInteger = LinearInteger { min: 0, max: 1 };
const VOICING_MAPPING: LinearInteger = LinearInteger { min: 0, max: 1 };
const GLIDE_MAPPING: Linear = Linear { min: 0.0, max: 1.0 }; // seconds
const OCTAVE_MAPPING: LinearInteger = LinearInteger { min: -2, max: 2 };
const TUNE_MAPPING: Linear = Linear { min: -100.0, max: 100.0 }; // cents
const TIME_MAPPING: Exponential = Exponential { min: 0.001, max: 5.0 }; // seconds

// Envelope defaults: a quick click-free attack, full sustain, short release (matches the box defaults).
pub const DEFAULT_ATTACK: f32 = 0.003;
pub const DEFAULT_DECAY: f32 = 0.1;
pub const DEFAULT_SUSTAIN: f32 = 1.0;
pub const DEFAULT_RELEASE: f32 = 0.01;

/// `engine_mode`: 0 = in tune (float oscillator), 1 = Z80 exact (u8 period engines).
pub const MODE_IN_TUNE: u8 = 0;
pub const MODE_Z80: u8 = 1;

/// `voicing`: 0 = polyphonic, 1 = monophonic (last note priority, legato, glide).
pub const VOICING_POLY: u8 = 0;
pub const VOICING_MONO: u8 = 1;
const MAX_HELD: usize = 16;
const DUTY_MAPPING: LinearInteger = LinearInteger { min: 10, max: 90 };
const NOISE_PITCH_MAPPING: LinearInteger = LinearInteger { min: 1, max: 20 };
const LFO_DEPTH_MAPPING: LinearInteger = LinearInteger { min: 0, max: 20 };
const LFO_SPEED_MAPPING: LinearInteger = LinearInteger { min: 1, max: 500 };

fn midi_to_period(pitch: f32) -> u8 {
    let freq = dsp::midi_to_hz(pitch);
    let half_cycle_target = CPU_CLOCK / (2.0 * freq as f64);
    let period = ((half_cycle_target - T_TOGGLE_OVERHEAD) / T_PER_TICK) + 1.0;
    (libm::round(period) as i64).clamp(1, 255) as u8
}

const DUTY_T_PER_COUNT: f64 = 57.0;
const DUTY_T_CYCLE_FIXED: f64 = 80.0;

/// Hi/lo counts of the duty engine for a full cycle at `freq` Hz; its cycle is 80 + 57 * (hi + lo) T-states.
fn duty_periods(freq: f32, duty: f64) -> (u8, u8) {
    let total = ((CPU_CLOCK / freq as f64 - DUTY_T_CYCLE_FIXED) / DUTY_T_PER_COUNT).max(2.0);
    let hi = libm::round(total * duty).clamp(1.0, 255.0);
    let lo = libm::round(total - hi).clamp(1.0, 255.0);
    (hi as u8, lo as u8)
}

#[derive(Clone, Copy, PartialEq)]
#[repr(u8)]
enum EngineKind {
    Tone = 0,
    Duty = 1,
    Noise = 2,
    Vibrato = 3,
}

impl EngineKind {
    fn from_index(i: u8) -> Self {
        match i {
            1 => Self::Duty,
            2 => Self::Noise,
            3 => Self::Vibrato,
            _ => Self::Tone,
        }
    }
}

/// In-tune 1-bit oscillator: a float phase accumulator, so any MIDI note is accurate
/// (the Z80 u8 period cannot reach low notes). Plain data: valid when zeroed.
#[derive(Clone, Copy)]
struct CleanOsc {
    phase: f32,
    freq: f32,
    duty: f32,
    lfo_phase: f32,
    lfo_hz: f32,
    lfo_depth: f32, // fraction of frequency, 0 = no vibrato
    target_freq: f32,
    glide_ratio: f32, // per-sample multiplier toward target_freq, 1 = no glide
}

impl CleanOsc {
    fn sample(&mut self, sample_rate: u32) -> f32 {
        let sr = sample_rate as f32;
        if self.glide_ratio > 0.0 && self.glide_ratio != 1.0 {
            self.freq *= self.glide_ratio;
            let arrived = if self.glide_ratio > 1.0 { self.freq >= self.target_freq } else { self.freq <= self.target_freq };
            if arrived {
                self.freq = self.target_freq;
                self.glide_ratio = 1.0;
            }
        }
        let mut f = self.freq;
        if self.lfo_depth > 0.0 {
            let tri = 4.0 * libm::fabsf(self.lfo_phase - 0.5) - 1.0; // -1..1 triangle
            f *= 1.0 + self.lfo_depth * tri;
            self.lfo_phase += self.lfo_hz / sr;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }
        }
        self.phase += f / sr;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        if self.phase < self.duty { 1.0 } else { -1.0 }
    }
}

/// Engine slots; `kind` 4 = in-tune oscillator.
#[repr(C)]
struct VoiceEngine {
    kind: u8,
    tone: core::mem::MaybeUninit<eno_state_zx::tone_1ch::ToneEngine>,
    clean: CleanOsc,
    duty: core::mem::MaybeUninit<eno_state_zx::tone_duty::DutyCycleEngine>,
    noise: core::mem::MaybeUninit<eno_state_zx::noise::NoiseEngine>,
    vibrato: core::mem::MaybeUninit<eno_state_zx::synthesis::VibratoEngine>,
}

impl VoiceEngine {
    fn sample(&mut self, sample_rate: u32) -> f32 {
        match self.kind {
            0 => unsafe { self.tone.assume_init_mut().sample(sample_rate) },
            1 => unsafe { self.duty.assume_init_mut().sample(sample_rate) },
            2 => unsafe { self.noise.assume_init_mut().sample(sample_rate) },
            3 => unsafe { self.vibrato.assume_init_mut().sample(sample_rate) },
            4 => self.clean.sample(sample_rate),
            _ => 0.0,
        }
    }
}

pub struct Voice {
    pub active: bool,
    pub id: u32,
    gain: f32,
    releasing: bool,
    adsr: Adsr,
    engine: VoiceEngine,
}

impl Voice {
    fn render_sample(&mut self, sample_rate: u32) -> f32 {
        if !self.active {
            return 0.0;
        }
        let raw = self.engine.sample(sample_rate);
        let env = self.adsr.next_value();
        if self.releasing && self.adsr.is_idle() {
            self.active = false;
            return 0.0;
        }
        raw * self.gain * env
    }
}

pub struct DeviceState {
    pub voices: [Voice; MAX_VOICES],
    pub sample_rate: u32,
    pub engine_selector: u8,
    pub duty_percent: u8,
    pub noise_pitch: u8,
    pub lfo_depth: u8,
    pub lfo_speed: u16,
    pub engine_mode: u8,
    pub octave: i32,
    pub tune_cents: f32,
    pub attack: f32,
    pub decay: f32,
    pub sustain: f32,
    pub release: f32,
    pub voicing: u8,
    pub glide_s: f32,
    pub held: [(u32, f32); MAX_HELD],
    pub held_len: u8,
    // bound parameter IDs (from bind_parameter, matched in parameter_changed)
    pub engine_id: u32,
    pub duty_id: u32,
    pub noise_pitch_id: u32,
    pub lfo_depth_id: u32,
    pub lfo_speed_id: u32,
    pub mode_id: u32,
    pub octave_id: u32,
    pub tune_id: u32,
    pub attack_id: u32,
    pub decay_id: u32,
    pub sustain_id: u32,
    pub release_id: u32,
    pub voicing_id: u32,
    pub glide_id: u32,
}

/// Read a float32 box field as unit 0..1 and map it onto an integer range.
fn mapped_unit(value: ParamValue, mapping: &LinearInteger) -> i32 {
    mapping.y(unit_value(value, &Linear::unipolar()))
}

fn push_held(state: &mut DeviceState, id: u32, pitch: f32) {
    remove_held(state, id);
    if state.held_len as usize == MAX_HELD {
        state.held.copy_within(1.., 0);
        state.held_len -= 1;
    }
    state.held[state.held_len as usize] = (id, pitch);
    state.held_len += 1;
}

fn remove_held(state: &mut DeviceState, id: u32) {
    let len = state.held_len as usize;
    if let Some(index) = state.held[..len].iter().position(|entry| entry.0 == id) {
        state.held.copy_within(index + 1..len, index);
        state.held_len -= 1;
    }
}

/// Build the voice engine for a note at `pitch` (MIDI, fractional).
fn start_engine(slot: &mut Voice, kind: EngineKind, in_tune: bool, pitch: f32, duty_percent: u8, noise_pitch: u8, lfo_depth: u8, lfo_speed: u16) {
    let period = midi_to_period(pitch);
    let freq = dsp::midi_to_hz(pitch);
    slot.engine.kind = kind as u8;
    if in_tune {
        let duty = if kind == EngineKind::Duty { duty_percent.clamp(10, 90) as f32 / 100.0 } else { 0.5 };
        let (depth, lfo_hz) = if kind == EngineKind::Vibrato {
            (lfo_depth as f32 / 20.0 * 0.03, lfo_speed as f32 / 50.0)
        } else {
            (0.0, 0.0)
        };
        slot.engine.kind = 4;
        slot.engine.clean = CleanOsc { phase: 0.0, freq, duty, lfo_phase: 0.0, lfo_hz, lfo_depth: depth, target_freq: freq, glide_ratio: 1.0 };
        return;
    }
    match kind {
        EngineKind::Tone => {
            slot.engine.tone.write(eno_state_zx::tone_1ch::ToneEngine::new(period));
        }
        EngineKind::Duty => {
            let (hi, lo) = duty_periods(freq, duty_percent.clamp(10, 90) as f64 / 100.0);
            slot.engine.duty.write(eno_state_zx::tone_duty::DutyCycleEngine::new(hi, lo));
        }
        EngineKind::Noise => {
            slot.engine.noise.write(eno_state_zx::noise::NoiseEngine::new(noise_pitch, 128));
        }
        EngineKind::Vibrato => {
            slot.engine.vibrato.write(eno_state_zx::synthesis::VibratoEngine::new(period, lfo_depth, lfo_speed));
        }
    }
}

/// Legato pitch change on a sounding voice: glides the in-tune oscillator, re-tunes the Z80 engines at once.
fn retune(slot: &mut Voice, pitch: f32, glide_s: f32, sample_rate: f32, mode: u8, duty_percent: u8, noise_pitch: u8, lfo_depth: u8, lfo_speed: u16) {
    let kind = EngineKind::from_index(slot.engine.kind);
    if slot.engine.kind == 4 {
        let target = dsp::midi_to_hz(pitch);
        let steps = glide_s * sample_rate;
        if steps >= 1.0 && slot.engine.clean.freq > 0.0 {
            slot.engine.clean.target_freq = target;
            slot.engine.clean.glide_ratio = libm::powf(target / slot.engine.clean.freq, 1.0 / steps);
        } else {
            slot.engine.clean.freq = target;
            slot.engine.clean.target_freq = target;
            slot.engine.clean.glide_ratio = 1.0;
        }
    } else if kind != EngineKind::Noise {
        let _ = mode;
        start_engine(slot, kind, false, pitch, duty_percent, noise_pitch, lfo_depth, lfo_speed);
    }
}

pub struct EnoStateDevice;

impl abi::Instrument for EnoStateDevice {
    type State = DeviceState;

    fn init(state: &mut DeviceState, sample_rate: f32) {
        state.sample_rate = sample_rate as u32;
        state.engine_selector = 0;
        state.engine_mode = MODE_IN_TUNE;
        state.duty_percent = 50;
        state.noise_pitch = 3;
        state.lfo_depth = 4;
        state.lfo_speed = 200;
        state.octave = 0;
        state.tune_cents = 0.0;
        state.attack = DEFAULT_ATTACK;
        state.decay = DEFAULT_DECAY;
        state.sustain = DEFAULT_SUSTAIN;
        state.release = DEFAULT_RELEASE;
        state.voicing = VOICING_POLY;
        state.glide_s = 0.0;
        state.held_len = 0;
        state.engine_id = abi::bind_parameter(&ENGINE_FIELD);
        state.duty_id = abi::bind_parameter(&DUTY_FIELD);
        state.noise_pitch_id = abi::bind_parameter(&NOISE_PITCH_FIELD);
        state.lfo_depth_id = abi::bind_parameter(&LFO_DEPTH_FIELD);
        state.lfo_speed_id = abi::bind_parameter(&LFO_SPEED_FIELD);
        state.mode_id = abi::bind_parameter(&MODE_FIELD);
        state.octave_id = abi::bind_parameter(&OCTAVE_FIELD);
        state.tune_id = abi::bind_parameter(&TUNE_FIELD);
        state.attack_id = abi::bind_parameter(&ATTACK_FIELD);
        state.decay_id = abi::bind_parameter(&DECAY_FIELD);
        state.sustain_id = abi::bind_parameter(&SUSTAIN_FIELD);
        state.release_id = abi::bind_parameter(&RELEASE_FIELD);
        state.voicing_id = abi::bind_parameter(&VOICING_FIELD);
        state.glide_id = abi::bind_parameter(&GLIDE_FIELD);
    }

    fn parameter_changed(state: &mut DeviceState, id: u32, value: ParamValue) {
        if id == state.mode_id {
            state.engine_mode = int_value(value, &MODE_MAPPING).clamp(0, 1) as u8;
        } else if id == state.engine_id {
            state.engine_selector = int_value(value, &ENGINE_MAPPING).clamp(0, 3) as u8;
        } else if id == state.duty_id {
            state.duty_percent = mapped_unit(value, &DUTY_MAPPING).clamp(10, 90) as u8;
        } else if id == state.noise_pitch_id {
            state.noise_pitch = mapped_unit(value, &NOISE_PITCH_MAPPING).clamp(1, 20) as u8;
        } else if id == state.lfo_depth_id {
            state.lfo_depth = mapped_unit(value, &LFO_DEPTH_MAPPING).clamp(0, 20) as u8;
        } else if id == state.lfo_speed_id {
            state.lfo_speed = mapped_unit(value, &LFO_SPEED_MAPPING).clamp(1, 500) as u16;
        } else if id == state.octave_id {
            state.octave = int_value(value, &OCTAVE_MAPPING).clamp(-2, 2);
        } else if id == state.tune_id {
            state.tune_cents = float_value(value, &TUNE_MAPPING).clamp(-100.0, 100.0);
        } else if id == state.attack_id {
            state.attack = float_value(value, &TIME_MAPPING).clamp(0.001, 5.0);
        } else if id == state.decay_id {
            state.decay = float_value(value, &TIME_MAPPING).clamp(0.001, 5.0);
        } else if id == state.sustain_id {
            state.sustain = float_value(value, &Linear::unipolar()).clamp(0.0, 1.0);
        } else if id == state.release_id {
            state.release = float_value(value, &TIME_MAPPING).clamp(0.001, 5.0);
        } else if id == state.voicing_id {
            state.voicing = int_value(value, &VOICING_MAPPING).clamp(0, 1) as u8;
            state.held_len = 0;
        } else if id == state.glide_id {
            state.glide_s = float_value(value, &GLIDE_MAPPING).clamp(0.0, 1.0);
        }
    }

    fn process_audio(state: &mut DeviceState, output: [&mut [f32]; 2], _block: &Block) {
        let [out_left, out_right] = output;
        let sr = state.sample_rate;
        for i in 0..out_left.len() {
            let mut mix = 0.0f32;
            for voice in state.voices.iter_mut() {
                if voice.active {
                    mix += voice.render_sample(sr);
                }
            }
            out_left[i] += mix;
            out_right[i] += mix;
        }
    }

    fn handle_event(state: &mut DeviceState, event: &EventRecord) {
        if event.kind == EVENT_NOTE_ON {
            let pitch = event.pitch as f32
                + state.octave as f32 * 12.0
                + (event.cent + state.tune_cents) / 100.0;
            if state.voicing == VOICING_MONO {
                push_held(state, event.id, pitch);
                let sample_rate = state.sample_rate as f32;
                let glide_s = state.glide_s;
                let (duty, noise, depth, speed) = (state.duty_percent, state.noise_pitch, state.lfo_depth, state.lfo_speed);
                let mode = state.engine_mode;
                if let Some(slot) = state.voices.iter_mut().find(|v| v.active && !v.releasing) {
                    slot.id = event.id;
                    retune(slot, pitch, glide_s, sample_rate, mode, duty, noise, depth, speed);
                    return;
                }
            }
            let kind = EngineKind::from_index(state.engine_selector);
            let in_tune = state.engine_mode == MODE_IN_TUNE && kind != EngineKind::Noise;
            let (duty, noise, depth, speed) = (state.duty_percent, state.noise_pitch, state.lfo_depth, state.lfo_speed);
            let sample_rate = state.sample_rate as f32;
            let (attack, decay, sustain, release) = (state.attack, state.decay, state.sustain, state.release);
            if let Some(slot) = state.voices.iter_mut().find(|v| !v.active) {
                slot.active = true;
                slot.id = event.id;
                slot.gain = event.velocity * VOICE_GAIN;
                slot.releasing = false;
                slot.adsr = Adsr::new(sample_rate);
                slot.adsr.set(attack, decay, sustain, release);
                slot.adsr.gate_on();
                start_engine(slot, kind, in_tune, pitch, duty, noise, depth, speed);
            }
        } else {
            let mut next: Option<(u32, f32)> = None;
            if state.voicing == VOICING_MONO {
                remove_held(state, event.id);
                if state.held_len > 0 {
                    next = Some(state.held[state.held_len as usize - 1]);
                }
            }
            let sample_rate = state.sample_rate as f32;
            let (glide_s, mode) = (state.glide_s, state.engine_mode);
            let (duty, noise, depth, speed) = (state.duty_percent, state.noise_pitch, state.lfo_depth, state.lfo_speed);
            for voice in state.voices.iter_mut() {
                if voice.active && voice.id == event.id && !voice.releasing {
                    if let Some((held_id, held_pitch)) = next {
                        voice.id = held_id;
                        retune(voice, held_pitch, glide_s, sample_rate, mode, duty, noise, depth, speed);
                    } else {
                        voice.releasing = true;
                        voice.adsr.gate_off();
                    }
                }
            }
        }
    }

    fn finish(state: &mut DeviceState, _output: [&mut [f32]; 2]) {
        for voice in state.voices.iter_mut() {
            if voice.active && voice.releasing && voice.adsr.is_idle() {
                voice.active = false;
            }
        }
    }

    fn reset(state: &mut DeviceState) {
        for voice in state.voices.iter_mut() {
            voice.active = false;
            voice.releasing = false;
            voice.adsr.force_stop();
        }
    }
}

/// Host-independent render for tests (mirrors device-sine's pattern).
pub fn render(
    state: &mut DeviceState,
    events: &[EventRecord],
    out_left: &mut [f32],
    out_right: &mut [f32],
    sample_rate: f32,
) {
    use abi::{Block, BlockFlags, Instrument};
    state.sample_rate = sample_rate as u32;
    out_left.fill(0.0);
    out_right.fill(0.0);
    let block = Block {
        index: 0,
        flags: BlockFlags(0),
        p0: 0.0,
        p1: 0.0,
        anchor: 0.0,
        anchor_frame: 0,
        s0: 0,
        s1: out_left.len() as u32,
        bpm: 120.0,
    };
    abi::dispatch_range::<EnoStateDevice>(state, [&mut *out_left, &mut *out_right], events, &block);
    EnoStateDevice::finish(state, [out_left, out_right]);
}

// ---- Device ABI exports ----

#[no_mangle]
pub extern "C" fn state_size(_sample_rate: f32) -> u32 {
    core::mem::size_of::<DeviceState>() as u32
}

#[no_mangle]
pub extern "C" fn kind() -> u32 {
    abi::DEVICE_KIND_INSTRUMENT
}

#[no_mangle]
pub extern "C" fn process(desc_ptr: u32) {
    let ports = unsafe { Ports::<DeviceState>::from_descriptor(desc_ptr) };
    abi::render_instrument::<EnoStateDevice>(ports);
}

#[no_mangle]
pub extern "C" fn init(state_ptr: u32, sample_rate: f32) {
    unsafe {
        abi::with_state(state_ptr, |state| {
            <EnoStateDevice as abi::Instrument>::init(state, sample_rate)
        })
    }
}

#[no_mangle]
pub extern "C" fn parameter_changed(state_ptr: u32, id: u32, kind: u32, value: f32, modulation: f32) {
    unsafe {
        abi::with_state(state_ptr, |state| {
            <EnoStateDevice as abi::Instrument>::parameter_changed(
                state,
                id,
                ParamValue::from_wire(kind, value, modulation),
            )
        })
    }
}

#[no_mangle]
pub extern "C" fn reset(state_ptr: u32) {
    unsafe {
        abi::with_state(state_ptr, |state: &mut DeviceState| {
            <EnoStateDevice as abi::Instrument>::reset(state)
        })
    }
}

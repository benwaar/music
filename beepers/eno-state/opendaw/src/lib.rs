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
use abi::{int_value, Block, EventRecord, ParamValue, Ports, EVENT_NOTE_ON};
use math::value_mapping::LinearInteger;

#[cfg(target_family = "wasm")]
#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    abi::panic_to_host(info)
}

const MAX_VOICES: usize = 16;
const VOICE_GAIN: f32 = 0.20;
const CPU_CLOCK: f64 = 3_500_000.0;
const T_PER_TICK: f64 = 24.0;
const T_TOGGLE_OVERHEAD: f64 = 57.0;

// Box schema field-key paths (stable keys for the host to bind)
const ENGINE_FIELD: [u16; 1] = [10];
const DUTY_FIELD: [u16; 1] = [11];
const NOISE_PITCH_FIELD: [u16; 1] = [12];
const LFO_DEPTH_FIELD: [u16; 1] = [13];
const LFO_SPEED_FIELD: [u16; 1] = [14];

// Value mappings for each parameter (uniform 0..1 → real value)
const ENGINE_MAPPING: LinearInteger = LinearInteger { min: 0, max: 3 };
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

#[repr(C)]
struct VoiceEngine {
    kind: u8,
    tone: core::mem::MaybeUninit<eno_state_zx::tone_2ch::Tone2chEngine>,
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
            _ => 0.0,
        }
    }
}

pub struct Voice {
    pub active: bool,
    pub id: u32,
    gain: f32,
    releasing: bool,
    release_samples: u32,
    engine: VoiceEngine,
}

impl Voice {
    fn render_sample(&mut self, sample_rate: u32) -> f32 {
        if !self.active {
            return 0.0;
        }
        let raw = self.engine.sample(sample_rate);
        if self.releasing {
            self.release_samples = self.release_samples.saturating_sub(1);
            if self.release_samples == 0 {
                self.active = false;
                return 0.0;
            }
            let fade = self.release_samples as f32 / 500.0;
            return raw * self.gain * fade.min(1.0);
        }
        raw * self.gain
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
    // bound parameter IDs (from bind_parameter, matched in parameter_changed)
    pub engine_id: u32,
    pub duty_id: u32,
    pub noise_pitch_id: u32,
    pub lfo_depth_id: u32,
    pub lfo_speed_id: u32,
}

pub struct EnoStateDevice;

impl abi::Instrument for EnoStateDevice {
    type State = DeviceState;

    fn init(state: &mut DeviceState, sample_rate: f32) {
        state.sample_rate = sample_rate as u32;
        state.engine_selector = 0;
        state.duty_percent = 50;
        state.noise_pitch = 3;
        state.lfo_depth = 4;
        state.lfo_speed = 200;
        state.engine_id = abi::bind_parameter(&ENGINE_FIELD);
        state.duty_id = abi::bind_parameter(&DUTY_FIELD);
        state.noise_pitch_id = abi::bind_parameter(&NOISE_PITCH_FIELD);
        state.lfo_depth_id = abi::bind_parameter(&LFO_DEPTH_FIELD);
        state.lfo_speed_id = abi::bind_parameter(&LFO_SPEED_FIELD);
    }

    fn parameter_changed(state: &mut DeviceState, id: u32, value: ParamValue) {
        if id == state.engine_id {
            state.engine_selector = int_value(value, &ENGINE_MAPPING).clamp(0, 3) as u8;
        } else if id == state.duty_id {
            state.duty_percent = int_value(value, &DUTY_MAPPING).clamp(10, 90) as u8;
        } else if id == state.noise_pitch_id {
            state.noise_pitch = int_value(value, &NOISE_PITCH_MAPPING).clamp(1, 20) as u8;
        } else if id == state.lfo_depth_id {
            state.lfo_depth = int_value(value, &LFO_DEPTH_MAPPING).clamp(0, 20) as u8;
        } else if id == state.lfo_speed_id {
            state.lfo_speed = int_value(value, &LFO_SPEED_MAPPING).clamp(1, 500) as u16;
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
            let period = midi_to_period(event.pitch as f32 + event.cent / 100.0);
            let kind = EngineKind::from_index(state.engine_selector);
            let sr = state.sample_rate;
            if let Some(slot) = state.voices.iter_mut().find(|v| !v.active) {
                slot.active = true;
                slot.id = event.id;
                slot.gain = event.velocity * VOICE_GAIN;
                slot.releasing = false;
                slot.release_samples = 0;
                slot.engine.kind = kind as u8;
                match kind {
                    EngineKind::Tone => {
                        let mut e = eno_state_zx::tone_2ch::Tone2chEngine::new(period, 1);
                        let _ = e.sample(sr);
                        slot.engine.tone.write(e);
                    }
                    EngineKind::Duty => {
                        let duty = state.duty_percent.clamp(10, 90) as f64 / 100.0;
                        let total_period = period as f64;
                        let hi = libm::round(total_period * duty).clamp(1.0, 255.0) as u8;
                        let lo = libm::round(total_period * (1.0 - duty)).clamp(1.0, 255.0) as u8;
                        slot.engine.duty.write(eno_state_zx::tone_duty::DutyCycleEngine::new(hi, lo));
                    }
                    EngineKind::Noise => {
                        slot.engine.noise.write(eno_state_zx::noise::NoiseEngine::new(
                            state.noise_pitch,
                            128,
                        ));
                    }
                    EngineKind::Vibrato => {
                        slot.engine.vibrato.write(eno_state_zx::synthesis::VibratoEngine::new(
                            period,
                            state.lfo_depth,
                            state.lfo_speed,
                        ));
                    }
                }
            }
        } else {
            for voice in state.voices.iter_mut() {
                if voice.active && voice.id == event.id && !voice.releasing {
                    voice.releasing = true;
                    voice.release_samples = 500;
                }
            }
        }
    }

    fn finish(state: &mut DeviceState, _output: [&mut [f32]; 2]) {
        for voice in state.voices.iter_mut() {
            if voice.active && voice.releasing && voice.release_samples == 0 {
                voice.active = false;
            }
        }
    }

    fn reset(state: &mut DeviceState) {
        for voice in state.voices.iter_mut() {
            voice.active = false;
            voice.releasing = false;
            voice.release_samples = 0;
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

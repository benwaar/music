#![no_std]

use core::panic::PanicInfo;

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

const MAX_VOICES: usize = 16;
const VOICE_GAIN: f32 = 0.20;
const CPU_CLOCK: f64 = 3_500_000.0;
const RELEASE_SAMPLES: u32 = 500;

fn midi_to_hz(midi_note: u8) -> f64 {
    440.0 * libm::pow(2.0, (midi_note as f64 - 69.0) / 12.0)
}

fn midi_to_period_tone(midi_note: u8) -> u8 {
    let half_cycle = CPU_CLOCK / (2.0 * midi_to_hz(midi_note));
    let period = ((half_cycle - 62.0) / 45.0) + 1.0;
    libm::round(period).clamp(1.0, 255.0) as u8
}

fn midi_to_duty_periods(midi_note: u8, duty_percent: u8) -> (u8, u8) {
    let freq = midi_to_hz(midi_note);
    let cycle_t = CPU_CLOCK / freq;
    let duty = duty_percent.clamp(10, 90) as f64 / 100.0;
    let phase_hi = (cycle_t - 16.0) * duty;
    let phase_lo = (cycle_t - 16.0) * (1.0 - duty);
    let hi = libm::round((phase_hi - 89.0) / 57.0 + 1.0).clamp(1.0, 255.0) as u8;
    let lo = libm::round((phase_lo - 89.0) / 57.0 + 1.0).clamp(1.0, 255.0) as u8;
    (hi, lo)
}

fn midi_to_period_vibrato(midi_note: u8) -> u8 {
    let half_cycle = CPU_CLOCK / (2.0 * midi_to_hz(midi_note));
    let period = ((half_cycle - 54.0) / 24.0) + 1.0;
    libm::round(period).clamp(1.0, 255.0) as u8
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
    fn from_u8(v: u8) -> Self {
        match v {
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
    tone: core::mem::MaybeUninit<eno_state_zx::tone_1ch::ToneEngine>,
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

struct Voice {
    active: bool,
    id: u32,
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
            let fade = self.release_samples as f32 / RELEASE_SAMPLES as f32;
            return raw * self.gain * fade.min(1.0);
        }
        raw * self.gain
    }
}

struct State {
    voices: [Voice; MAX_VOICES],
    sample_rate: u32,
    next_id: u32,
    engine_selector: u8,
    duty_percent: u8,
    noise_pitch: u8,
    lfo_depth: u8,
    lfo_speed: u16,
}

static mut STATE: State = State {
    voices: {
        const VOICE_INIT: Voice = Voice {
            active: false,
            id: 0,
            gain: 0.0,
            releasing: false,
            release_samples: 0,
            engine: VoiceEngine {
                kind: 0,
                tone: core::mem::MaybeUninit::uninit(),
                duty: core::mem::MaybeUninit::uninit(),
                noise: core::mem::MaybeUninit::uninit(),
                vibrato: core::mem::MaybeUninit::uninit(),
            },
        };
        [VOICE_INIT; MAX_VOICES]
    },
    sample_rate: 48000,
    next_id: 1,
    engine_selector: 0,
    duty_percent: 50,
    noise_pitch: 3,
    lfo_depth: 4,
    lfo_speed: 200,
};

#[no_mangle]
pub extern "C" fn init(sample_rate: f32) {
    unsafe {
        STATE.sample_rate = sample_rate as u32;
        STATE.next_id = 1;
        STATE.engine_selector = 0;
        STATE.duty_percent = 50;
        STATE.noise_pitch = 3;
        STATE.lfo_depth = 4;
        STATE.lfo_speed = 200;
        for voice in STATE.voices.iter_mut() {
            voice.active = false;
            voice.releasing = false;
        }
    }
}

#[no_mangle]
pub extern "C" fn note_on(midi_note: u8, velocity: f32) -> u32 {
    unsafe {
        let kind = EngineKind::from_u8(STATE.engine_selector);
        let sr = STATE.sample_rate;
        let id = STATE.next_id;
        STATE.next_id = STATE.next_id.wrapping_add(1);
        if STATE.next_id == 0 {
            STATE.next_id = 1;
        }

        let slot = match STATE.voices.iter_mut().find(|v| !v.active) {
            Some(s) => s,
            None => return 0,
        };

        slot.active = true;
        slot.id = id;
        slot.gain = velocity * VOICE_GAIN;
        slot.releasing = false;
        slot.release_samples = 0;
        slot.engine.kind = kind as u8;

        match kind {
            EngineKind::Tone => {
                let period = midi_to_period_vibrato(midi_note);
                slot.engine.tone.write(eno_state_zx::tone_1ch::ToneEngine::new(period));
            }
            EngineKind::Duty => {
                let (hi, lo) = midi_to_duty_periods(midi_note, STATE.duty_percent);
                slot.engine.duty.write(eno_state_zx::tone_duty::DutyCycleEngine::new(hi, lo));
            }
            EngineKind::Noise => {
                slot.engine.noise.write(eno_state_zx::noise::NoiseEngine::new(
                    STATE.noise_pitch,
                    128,
                ));
            }
            EngineKind::Vibrato => {
                let period = midi_to_period_vibrato(midi_note);
                slot.engine.vibrato.write(eno_state_zx::synthesis::VibratoEngine::new(
                    period,
                    STATE.lfo_depth,
                    STATE.lfo_speed,
                ));
            }
        }

        id
    }
}

#[no_mangle]
pub extern "C" fn note_off(voice_id: u32) {
    unsafe {
        for voice in STATE.voices.iter_mut() {
            if voice.active && voice.id == voice_id && !voice.releasing {
                voice.releasing = true;
                voice.release_samples = RELEASE_SAMPLES;
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn set_engine(kind: u8) {
    unsafe {
        STATE.engine_selector = kind.min(3);
    }
}

#[no_mangle]
pub extern "C" fn set_param(id: u8, value: f32) {
    let v = value.clamp(0.0, 1.0);
    unsafe {
        match id {
            0 => STATE.duty_percent = (10.0 + v * 80.0) as u8,
            1 => STATE.noise_pitch = (1.0 + v * 19.0) as u8,
            2 => STATE.lfo_depth = (v * 20.0) as u8,
            3 => STATE.lfo_speed = (1.0 + v * 499.0) as u16,
            _ => {}
        }
    }
}

#[no_mangle]
pub extern "C" fn render(out_ptr: *mut f32, num_samples: u32) {
    unsafe {
        let sr = STATE.sample_rate;
        let buf = core::slice::from_raw_parts_mut(out_ptr, num_samples as usize);
        for sample in buf.iter_mut() {
            let mut mix = 0.0f32;
            for voice in STATE.voices.iter_mut() {
                if voice.active {
                    mix += voice.render_sample(sr);
                }
            }
            *sample = mix;
        }
    }
}

#[no_mangle]
pub extern "C" fn alloc(size: u32) -> *mut u8 {
    static mut HEAP: [u8; 65536] = [0u8; 65536];
    static mut OFFSET: u32 = 0;
    unsafe {
        let aligned = (OFFSET + 3) & !3;
        if aligned + size > 65536 {
            return core::ptr::null_mut();
        }
        let ptr = HEAP.as_mut_ptr().add(aligned as usize);
        OFFSET = aligned + size;
        ptr
    }
}

use nih_plug::prelude::*;
use std::sync::Arc;

use eno_state_zx::noise::NoiseEngine;
use eno_state_zx::synthesis::VibratoEngine;
use eno_state_zx::tone_2ch::Tone2chEngine;
use eno_state_zx::tone_duty::DutyCycleEngine;

fn midi_note_to_period(note: u8) -> u8 {
    let freq = 440.0_f64 * 2.0_f64.powf((note as f64 - 69.0) / 12.0);
    let period = (3_500_000.0 / (2.0 * freq * 45.0)).round() as i64;
    period.clamp(1, 255) as u8
}

enum ActiveEngine {
    Tone(Tone2chEngine),
    Duty(DutyCycleEngine),
    Noise(NoiseEngine),
    Vibrato(VibratoEngine),
    Silent,
}

struct BeeperSynth {
    params: Arc<BeeperParams>,
    active: ActiveEngine,
    sample_rate: u32,
}

#[derive(Params)]
struct BeeperParams {
    #[id = "engine"]
    pub engine: IntParam,
    #[id = "detune"]
    pub detune: IntParam,
    #[id = "duty"]
    pub duty: IntParam,
    #[id = "noise_pitch"]
    pub noise_pitch: IntParam,
    #[id = "lfo_depth"]
    pub lfo_depth: IntParam,
    #[id = "lfo_speed"]
    pub lfo_speed: IntParam,
}

impl Default for BeeperParams {
    fn default() -> Self {
        Self {
            engine: IntParam::new("Engine", 0, IntRange::Linear { min: 0, max: 3 }),
            detune: IntParam::new("Detune", 1, IntRange::Linear { min: 1, max: 127 }),
            duty: IntParam::new("Duty", 50, IntRange::Linear { min: 10, max: 90 }),
            noise_pitch: IntParam::new("Noise Pitch", 3, IntRange::Linear { min: 1, max: 20 }),
            lfo_depth: IntParam::new("LFO Depth", 4, IntRange::Linear { min: 0, max: 20 }),
            lfo_speed: IntParam::new("LFO Speed", 200, IntRange::Linear { min: 1, max: 500 }),
        }
    }
}

impl Default for BeeperSynth {
    fn default() -> Self {
        Self {
            params: Arc::new(BeeperParams::default()),
            active: ActiveEngine::Silent,
            sample_rate: 44100,
        }
    }
}

impl Plugin for BeeperSynth {
    const NAME: &'static str = "Beepers";
    const VENDOR: &'static str = "Eno State";
    const URL: &'static str = "https://benwaar.github.io/music/eno-state";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: None,
        main_output_channels: NonZeroU32::new(2),
        ..AudioIOLayout::const_default()
    }];

    const MIDI_INPUT: MidiConfig = MidiConfig::Basic;
    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn initialize(
        &mut self,
        _audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        _context: &mut impl InitContext<Self>,
    ) -> bool {
        self.sample_rate = buffer_config.sample_rate as u32;
        true
    }

    fn reset(&mut self) {
        self.active = ActiveEngine::Silent;
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let sample_rate = self.sample_rate;
        let mut next_event = context.next_event();

        for (sample_id, channel_samples) in buffer.iter_samples().enumerate() {
            while let Some(event) = next_event {
                if event.timing() > sample_id as u32 {
                    break;
                }
                match event {
                    NoteEvent::NoteOn { note, velocity, .. } if velocity > 0.0 => {
                        let engine_id = self.params.engine.value();
                        let period = midi_note_to_period(note);
                        self.active = match engine_id {
                            0 => {
                                let detune = self.params.detune.value() as u16;
                                let ch2 = (period as u16 + detune).min(255).max(1) as u8;
                                let mut e = Tone2chEngine::new(period, ch2);
                                e.set_note(period, ch2);
                                ActiveEngine::Tone(e)
                            }
                            1 => {
                                let pct = self.params.duty.value() as u16;
                                let hi = ((period as u16 * pct) / 100).clamp(1, 255) as u8;
                                let lo = ((period as u16 * (100 - pct)) / 100).clamp(1, 255) as u8;
                                let mut e = DutyCycleEngine::new(hi, lo);
                                e.set_note(hi, lo);
                                ActiveEngine::Duty(e)
                            }
                            2 => {
                                // NoiseEngine has no set_note — reconstruct on each NoteOn.
                                // Lower MIDI notes → longer burst (deeper kick); higher → shorter (hiss).
                                let noise_pitch = self.params.noise_pitch.value() as u8;
                                let burst_len = (128u16.saturating_sub(note as u16)).clamp(1, 255) as u8;
                                ActiveEngine::Noise(NoiseEngine::new(noise_pitch, burst_len))
                            }
                            3 => {
                                let depth = self.params.lfo_depth.value() as u8;
                                let speed = self.params.lfo_speed.value() as u16;
                                let mut e = VibratoEngine::new(period, depth, speed);
                                e.set_note(period);
                                ActiveEngine::Vibrato(e)
                            }
                            _ => ActiveEngine::Silent,
                        };
                    }
                    NoteEvent::NoteOn { .. } | NoteEvent::NoteOff { .. } => {
                        self.active = ActiveEngine::Silent;
                    }
                    _ => {}
                }
                next_event = context.next_event();
            }

            let s = match &mut self.active {
                ActiveEngine::Tone(e) => e.sample(sample_rate),
                ActiveEngine::Duty(e) => e.sample(sample_rate),
                ActiveEngine::Noise(e) => e.sample(sample_rate),
                ActiveEngine::Vibrato(e) => e.sample(sample_rate),
                ActiveEngine::Silent => 0.0,
            };

            for channel_sample in channel_samples {
                *channel_sample = s;
            }
        }

        ProcessStatus::Normal
    }
}

impl ClapPlugin for BeeperSynth {
    const CLAP_ID: &'static str = "io.github.benwaar.eno-state-beepers";
    const CLAP_DESCRIPTION: Option<&'static str> = Some("1-bit ZX Spectrum beeper synth — 4 engines from Z80 assembly");
    const CLAP_MANUAL_URL: Option<&'static str> = Some("https://benwaar.github.io/music/eno-state");
    const CLAP_SUPPORT_URL: Option<&'static str> = Some("https://github.com/benwaar/music/issues");
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::Synthesizer,
        ClapFeature::Mono,
    ];
}

impl Vst3Plugin for BeeperSynth {
    const VST3_CLASS_ID: [u8; 16] = *b"EnoStateZX_v0001";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[
        Vst3SubCategory::Synth,
        Vst3SubCategory::Instrument,
    ];
}

nih_export_clap!(BeeperSynth);
nih_export_vst3!(BeeperSynth);

use nih_plug::prelude::*;

use crate::engines;

struct BeeperSynth {
    params: std::sync::Arc<BeeperParams>,
    engine: engines::Oscillator,
}

#[derive(Params)]
struct BeeperParams {
    #[id = "period"]
    period: IntParam,

    #[id = "duty"]
    duty: FloatParam,
}

impl Default for BeeperSynth {
    fn default() -> Self {
        Self {
            params: std::sync::Arc::new(BeeperParams::default()),
            engine: engines::Oscillator::new(440.0, 44100, 0.5),
        }
    }
}

impl Default for BeeperParams {
    fn default() -> Self {
        Self {
            period: IntParam::new("Period", 86, IntRange::Linear { min: 1, max: 255 }),
            duty: FloatParam::new("Duty", 0.5, FloatRange::Linear { min: 0.05, max: 0.95 }),
        }
    }
}

impl Plugin for BeeperSynth {
    const NAME: &'static str = "Beeper Synth";
    const VENDOR: &'static str = "beepers";
    const URL: &'static str = "";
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

    fn params(&self) -> std::sync::Arc<dyn Params> {
        self.params.clone()
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        // TODO: read MIDI events from context, map to oscillator
        let _ = (buffer, context);
        ProcessStatus::Normal
    }
}

impl ClapPlugin for BeeperSynth {
    const CLAP_ID: &'static str = "com.beepers.synth";
    const CLAP_DESCRIPTION: Option<&'static str> = Some("1-bit beeper engine synth");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[ClapFeature::Synthesizer, ClapFeature::Mono];
}

impl Vst3Plugin for BeeperSynth {
    const VST3_CLASS_ID: [u8; 16] = *b"BeeperSynthV0001";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[
        Vst3SubCategory::Synth,
        Vst3SubCategory::Instrument,
    ];
}

nih_export_clap!(BeeperSynth);
nih_export_vst3!(BeeperSynth);

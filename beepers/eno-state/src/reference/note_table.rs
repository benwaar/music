use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Waveform {
    Square,
    Pulse,
    Triangle,
    Sawtooth,
    Noise,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effect {
    Vibrato,
    Slide,
    Arpeggio,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteEvent {
    pub pitch_hz: f64,
    pub duration_ms: f64,
    #[serde(default)]
    pub channel: u8,
    pub waveform: Waveform,
    #[serde(default = "default_duty")]
    pub duty_cycle: f64,
    #[serde(default = "default_volume")]
    pub volume: f64,
    #[serde(default)]
    pub effects: Vec<Effect>,
}

fn default_duty() -> f64 {
    0.5
}

fn default_volume() -> f64 {
    0.8
}

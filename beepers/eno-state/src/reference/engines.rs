use crate::note_table::Waveform;

pub struct Oscillator {
    phase: f64,
    phase_inc: f64,
    duty_cycle: f64,
    lfsr: u16,
}

impl Oscillator {
    pub fn new(pitch_hz: f64, sample_rate: u32, duty_cycle: f64) -> Self {
        Self {
            phase: 0.0,
            phase_inc: pitch_hz / sample_rate as f64,
            duty_cycle,
            lfsr: 0x7FFF,
        }
    }

    pub fn sample(&mut self, waveform: Waveform) -> f32 {
        let out = match waveform {
            Waveform::Square => {
                if self.phase < 0.5 { 1.0 } else { -1.0 }
            }
            Waveform::Pulse => {
                if self.phase < self.duty_cycle { 1.0 } else { -1.0 }
            }
            Waveform::Triangle => {
                if self.phase < 0.5 {
                    (4.0 * self.phase - 1.0) as f32
                } else {
                    (3.0 - 4.0 * self.phase) as f32
                }
            }
            Waveform::Sawtooth => {
                (2.0 * self.phase - 1.0) as f32
            }
            Waveform::Noise => {
                let bit = (self.lfsr ^ (self.lfsr >> 1)) & 1;
                self.lfsr = (self.lfsr >> 1) | (bit << 14);
                if self.lfsr & 1 == 1 { 1.0 } else { -1.0 }
            }
        };

        self.phase += self.phase_inc;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }

        match waveform {
            Waveform::Triangle | Waveform::Sawtooth => out,
            _ => out as f32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_alternates() {
        let mut osc = Oscillator::new(1.0, 4, 0.5);
        let samples: Vec<f32> = (0..4).map(|_| osc.sample(Waveform::Square)).collect();
        assert_eq!(samples[0], 1.0);
        assert_eq!(samples[1], 1.0);
        assert_eq!(samples[2], -1.0);
        assert_eq!(samples[3], -1.0);
    }

    #[test]
    fn pulse_respects_duty() {
        let mut osc = Oscillator::new(1.0, 4, 0.25);
        let samples: Vec<f32> = (0..4).map(|_| osc.sample(Waveform::Pulse)).collect();
        assert_eq!(samples[0], 1.0);
        assert_eq!(samples[1], -1.0);
        assert_eq!(samples[2], -1.0);
        assert_eq!(samples[3], -1.0);
    }

    #[test]
    fn triangle_spans_range() {
        let mut osc = Oscillator::new(1.0, 1000, 0.5);
        let samples: Vec<f32> = (0..1000).map(|_| osc.sample(Waveform::Triangle)).collect();
        let max = samples.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let min = samples.iter().cloned().fold(f32::INFINITY, f32::min);
        assert!(max > 0.9, "peak should reach near 1.0, got {max}");
        assert!(min < -0.9, "trough should reach near -1.0, got {min}");
    }

    #[test]
    fn sawtooth_ramps() {
        let mut osc = Oscillator::new(1.0, 4, 0.5);
        let samples: Vec<f32> = (0..4).map(|_| osc.sample(Waveform::Sawtooth)).collect();
        assert!(samples[0] < samples[1]);
        assert!(samples[1] < samples[2]);
        assert!(samples[2] < samples[3]);
    }

    #[test]
    fn noise_produces_values() {
        let mut osc = Oscillator::new(440.0, 44100, 0.5);
        let samples: Vec<f32> = (0..100).map(|_| osc.sample(Waveform::Noise)).collect();
        assert!(samples.iter().any(|&s| s == 1.0));
        assert!(samples.iter().any(|&s| s == -1.0));
    }
}

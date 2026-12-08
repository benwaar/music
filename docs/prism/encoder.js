const CHROMATIC = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
const FLAT_TO_SHARP = {
  Cb: 'B', Db: 'C#', Eb: 'D#', Fb: 'E',
  Gb: 'F#', Ab: 'G#', Bb: 'A#',
};

const NOTE_TO_MIDI = { Rest: -1 };
for (let octave = 3; octave < 7; octave++) {
  const base = 48 + (octave - 3) * 12;
  CHROMATIC.forEach((name, i) => {
    NOTE_TO_MIDI[`${name}${octave}`] = base + i;
  });
  for (const [flat, sharp] of Object.entries(FLAT_TO_SHARP)) {
    NOTE_TO_MIDI[`${flat}${octave}`] = NOTE_TO_MIDI[`${sharp}${octave}`];
  }
}

const MAX_SEQ_LEN = 128;

export function encodeMelody(notes) {
  const arr = new Float32Array(MAX_SEQ_LEN * 2);
  const len = Math.min(notes.length, MAX_SEQ_LEN);
  for (let i = 0; i < len; i++) {
    const midi = NOTE_TO_MIDI[notes[i].note];
    arr[i * 2] = midi !== undefined ? midi : -1;
    arr[i * 2 + 1] = notes[i].beats;
  }
  return arr;
}

"""Render 5 synthetic melodies to WAV for ear-checking.

Output: _data/audio/synthetic/<title>.wav
Run:    ./run.sh python scripts/listen.py
"""

from pathlib import Path

from prism.data.loader import load_melodies
from prism.data.playback import render_audio

_MELODIES_DIR = Path(__file__).parent.parent / "data" / "melodies"
_AUDIO_DIR = Path(__file__).parent.parent / "_data" / "audio" / "synthetic"
_SAMPLE_COUNT = 5


def main() -> None:
    _AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    melodies = load_melodies(_MELODIES_DIR)
    if not melodies:
        print(f"No melodies found in {_MELODIES_DIR}")
        return

    sample = melodies[:_SAMPLE_COUNT]
    print(f"Rendering {len(sample)} melodies to {_AUDIO_DIR}/\n")

    for melody in sample:
        safe_name = melody.title.lower().replace(" ", "-").replace("/", "-")
        out_path = _AUDIO_DIR / f"{safe_name}.wav"
        render_audio(melody, out_path)
        print(f"  {melody.title:40s} → {out_path.name}")

    print(f"\nDone. {len(sample)} WAV files in {_AUDIO_DIR}/")


if __name__ == "__main__":
    main()

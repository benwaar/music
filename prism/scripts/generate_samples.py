"""Generate and score random samples from the VAE latent space.

Samples 20 random latent vectors from N(0,1), decodes each through the
trained MelodyVAE, scores with the music theory validator, and renders
to WAV.

Usage:
    python scripts/generate_samples.py

Outputs:
    _data/audio/generated/sample_*.wav    — rendered WAV per sample
    _data/reports/generation_quality.json — per-sample scores + comparison
    stdout                                — mean score vs corpus average
"""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from prism.data.encoder import NOTE_TO_MIDI
from prism.data.music_theory import score_melody, MelodyScore
from prism.data.playback import render_audio
from prism.models.vae import MelodyVAE
from prism.schemas.config import DataConfig, TrainingConfig, VAEConfig
from prism.schemas.melody import Analysis, Melody, Note

_CHECKPOINT = Path("_data/checkpoints/vae_latest.pt")
_AUDIO_DIR = Path("_data/audio/generated")
_REPORTS_DIR = Path("_data/reports")
_CORPUS_QUALITY = Path("_data/reports/corpus_quality.json")

_N_SAMPLES = 20
_DEFAULT_TEMPO = 120
_INPUT_DIM = 2
_MAX_SEQ_LEN = 128
_LATENT_DIM = 32
_HIDDEN_DIM = 128

# Build reverse MIDI → note name lookup (prefer naturals / sharps over enharmonic flats)
_MIDI_TO_NOTE: dict[int, str] = {}
for _note_name, _midi_int in NOTE_TO_MIDI.items():
    if _note_name == "Rest":
        continue
    if _midi_int not in _MIDI_TO_NOTE:
        _MIDI_TO_NOTE[_midi_int] = _note_name
    elif "b" in _note_name and "#" not in _MIDI_TO_NOTE[_midi_int]:
        # Prefer the sharp/natural we already have
        pass
    else:
        _MIDI_TO_NOTE[_midi_int] = _note_name

_MIDI_MIN = min(_MIDI_TO_NOTE.keys())
_MIDI_MAX = max(_MIDI_TO_NOTE.keys())


def _load_model() -> MelodyVAE:
    """Load the trained MelodyVAE from the latest checkpoint."""
    if not _CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {_CHECKPOINT}\n"
            "Run scripts/train_vae.py first."
        )
    config = VAEConfig(
        training=TrainingConfig(
            latent_dim=_LATENT_DIM,
            hidden_dim=_HIDDEN_DIM,
        ),
        data=DataConfig(
            data_dir=Path("_data/melodies/imported"),
            max_seq_len=_MAX_SEQ_LEN,
        ),
    )
    model = MelodyVAE(
        input_dim=_INPUT_DIM,
        seq_len=_MAX_SEQ_LEN,
        config=config.training,
    )
    state = torch.load(_CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def _tensor_to_notes(seq: torch.Tensor) -> list[Note]:
    """Convert decoder output (seq_len, 2) to a list of Note objects.

    Col 0: MIDI pitch (float) — round to nearest int, clamp to [48, 95].
    Col 1: beat duration (float) — clip to > 0.

    Rows with beat ≤ 0.05 are treated as padding and skipped.
    """
    notes: list[Note] = []
    for step in seq:
        pitch_raw = float(step[0].item())
        beats_raw = float(step[1].item())

        if beats_raw <= 0.05:
            continue  # padding row

        beats = max(0.1, round(beats_raw * 2) / 2)  # snap to nearest 0.5 beats

        midi_int = int(round(pitch_raw))
        if midi_int < 0 or midi_int < _MIDI_MIN - 6:
            note_name = "Rest"
        else:
            midi_clamped = max(_MIDI_MIN, min(_MIDI_MAX, midi_int))
            note_name = _MIDI_TO_NOTE[midi_clamped]

        try:
            notes.append(Note(note=note_name, beats=beats))
        except Exception:
            notes.append(Note(note="Rest", beats=1.0))

    return notes


def _make_melody(notes: list[Note], idx: int) -> Optional[Melody]:
    """Wrap notes in a Melody, returning None if the note list is degenerate."""
    # Filter to non-trivial notes
    valid = [n for n in notes if n.beats >= 0.1]
    if len(valid) < 2:
        return None
    try:
        return Melody(
            title=f"generated_{idx:02d}",
            tempo=_DEFAULT_TEMPO,
            analysis=Analysis(mood="generated"),
            notes=valid,
        )
    except Exception:
        return None


def _corpus_average() -> Optional[float]:
    """Read mean overall_score from pre-computed corpus_quality.json."""
    if not _CORPUS_QUALITY.exists():
        return None
    try:
        data = json.loads(_CORPUS_QUALITY.read_text())
        return float(data["summary"]["mean"])
    except Exception:
        return None


def main() -> None:
    _AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {_CHECKPOINT} ...")
    model = _load_model()

    print(f"Sampling {_N_SAMPLES} random latent vectors (dim={_LATENT_DIM}) ...")
    torch.manual_seed(42)
    z = torch.randn(_N_SAMPLES, _LATENT_DIM)

    with torch.no_grad():
        decoded = model.decoder(z)  # (N, seq_len, 2)

    print("Decoding, scoring, and rendering ...\n")

    per_sample: list[dict[str, object]] = []
    scores_valid: list[float] = []
    skipped = 0

    for i in range(_N_SAMPLES):
        seq = decoded[i]  # (seq_len, 2)
        notes = _tensor_to_notes(seq)
        melody = _make_melody(notes, i)

        if melody is None:
            print(f"  sample_{i:02d}: skipped — not enough valid notes")
            skipped += 1
            per_sample.append({
                "sample": f"sample_{i:02d}",
                "status": "skipped",
                "reason": "degenerate note sequence",
            })
            continue

        # Score
        ms: MelodyScore = score_melody(melody)

        # Render audio
        wav_path = _AUDIO_DIR / f"sample_{i:02d}.wav"
        render_audio(melody, wav_path)

        scores_valid.append(ms.overall_score)
        per_sample.append({
            "sample": f"sample_{i:02d}",
            "status": "ok",
            "wav": str(wav_path),
            "note_count": len(melody.notes),
            "overall_score": round(ms.overall_score, 4),
            "key_name": ms.key_name,
            "mode": ms.mode,
            "tonal_clarity": round(ms.tonal_clarity, 4),
            "proportion_inscale": round(ms.proportion_inscale, 4),
            "stepwise_motion": round(ms.stepwise_motion, 4),
            "pitch_range": ms.pitch_range,
            "mean_pitch": round(ms.mean_pitch, 2),
            "npvi": round(ms.npvi, 4),
        })
        print(
            f"  sample_{i:02d}: score={ms.overall_score:.3f}  "
            f"key={ms.key_name}  notes={len(melody.notes)}  "
            f"wav={wav_path.name}"
        )

    gen_mean = sum(scores_valid) / max(len(scores_valid), 1) if scores_valid else 0.0
    corpus_mean = _corpus_average()

    report = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "n_samples": _N_SAMPLES,
            "latent_dim": _LATENT_DIM,
            "default_tempo": _DEFAULT_TEMPO,
            "checkpoint": str(_CHECKPOINT),
        },
        "summary": {
            "generated": len(scores_valid),
            "skipped": skipped,
            "mean_overall_score": round(gen_mean, 4),
            "corpus_mean_overall_score": round(corpus_mean, 4) if corpus_mean is not None else None,
        },
        "per_sample": per_sample,
    }
    report_path = _REPORTS_DIR / "generation_quality.json"
    report_path.write_text(json.dumps(report, indent=2))

    print(f"\n=== Generation Quality ===")
    print(f"Generated:         {len(scores_valid)}/{_N_SAMPLES} valid samples")
    print(f"Generated avg score: {gen_mean:.3f}")
    if corpus_mean is not None:
        print(f"Corpus avg score:    {corpus_mean:.3f}")
        delta = gen_mean - corpus_mean
        direction = "above" if delta >= 0 else "below"
        print(f"Delta:               {abs(delta):.3f} {direction} corpus average")
    print(f"\nReport: {report_path}")
    print(f"Audio:  {_AUDIO_DIR}/")


if __name__ == "__main__":
    main()

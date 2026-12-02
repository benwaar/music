"""Latent space interpolation between melody pairs.

Loads a trained MelodyVAE, encodes pairs of contrasting melodies,
walks 10 steps between their latent vectors, decodes each step,
and renders audio to WAV files.

Usage:
    python scripts/interpolate.py

Outputs:
    _data/audio/interpolation/pair_N_step_M.wav  — WAV for each decoded step

Pairs:
    1. Bright+flowing  ↔  melancholic+angular
    2. Medium energy   ↔  low energy
    3. Random control  (two unrelated melodies)
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from prism.data.encoder import NOTE_TO_MIDI, pad_or_truncate, encode_notes
from prism.data.loader import load_melody
from prism.data.playback import render_audio
from prism.models.vae import MelodyVAE
from prism.schemas.config import TrainingConfig
from prism.schemas.melody import Analysis, Melody, Note
from prism.viz.latent import interpolate

_CHECKPOINT = Path("_data/checkpoints/vae_latest.pt")
_DATA_DIR = Path("_data/melodies/imported")
_AUDIO_DIR = Path("_data/audio/interpolation")

# Match train_vae.py constants exactly
_INPUT_DIM = 2
_MAX_SEQ_LEN = 128
_LATENT_DIM = 32
_HIDDEN_DIM = 128
_STEPS = 10

# Contrasting pairs: (filename_stem_A, filename_stem_B, description)
_PAIRS: list[tuple[str, str, str]] = [
    (
        "All-4-One_-_I_Swear.1",          # bright, flowing
        "2_Brothers_on_the_4th_Floor_-_Dreams",  # melancholic, angular
        "bright+flowing vs melancholic+angular",
    ),
    (
        "ABBA_-_Hole_In_Your_Soul",        # medium energy
        "10cc_-_The_Things_We_Do_for_Love",  # low energy
        "medium energy vs low energy",
    ),
    (
        "Johannes_Brahms_-_Liebeslieder_Waltz,_Op._52,_No._6",  # random A
        "Jackson_Michael_-_One_Day_In_Your_Life",               # random B
        "random control",
    ),
]

# MIDI → note name lookup (reverse of NOTE_TO_MIDI, keeping the first mapping per midi value)
_MIDI_TO_NOTE: dict[int, str] = {}
for _note_name, _midi_val in NOTE_TO_MIDI.items():
    if _midi_val != -1 and _midi_val not in _MIDI_TO_NOTE:
        _MIDI_TO_NOTE[_midi_val] = _note_name


def _tensor_to_melody(tensor: torch.Tensor, tempo: int = 120) -> Melody:
    """Convert a decoded (seq_len, 2) tensor to a Melody object.

    Column 0: MIDI pitch (float, rounds to nearest int; 0 or negative → Rest)
    Column 1: beat duration (clipped to >= 0.25 so notes are audible)
    """
    notes: list[Note] = []
    for row in tensor:
        midi_raw = round(row[0].item())
        beats = max(0.25, float(row[1].item()))

        if midi_raw <= 0:
            note_str = "Rest"
        else:
            # Clamp to the range we know about
            midi_clamped = max(48, min(midi_raw, 83))  # C3–B6
            note_str = _MIDI_TO_NOTE.get(midi_clamped, "C4")

        notes.append(Note(note=note_str, beats=beats))

    # Trim trailing rests, keep at least 2 notes
    while len(notes) > 2 and notes[-1].note == "Rest":
        notes.pop()

    if len(notes) < 2:
        notes = [Note(note="C4", beats=1.0), Note(note="G4", beats=1.0)]

    return Melody(
        title="interpolated",
        tempo=tempo,
        analysis=Analysis(mood="neutral"),
        notes=notes,
    )


def _cosine_similarity(z1: torch.Tensor, z2: torch.Tensor) -> float:
    """Cosine similarity between two 1D tensors — higher = closer in latent space."""
    dot = torch.dot(z1, z2).item()
    norm = (z1.norm() * z2.norm()).item()
    return dot / norm if norm > 0 else 0.0


def _smoothness_score(steps: list[torch.Tensor]) -> list[float]:
    """Step-to-step cosine similarities — a rough proxy for transition smoothness."""
    sims: list[float] = []
    for i in range(len(steps) - 1):
        sims.append(_cosine_similarity(steps[i].flatten(), steps[i + 1].flatten()))
    return sims


def main() -> None:
    _AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    # Build model (architecture must match what was trained)
    training_config = TrainingConfig(
        latent_dim=_LATENT_DIM,
        hidden_dim=_HIDDEN_DIM,
        lr=1e-3,
        epochs=50,
        batch_size=16,
        kl_weight=1.0,
    )
    model = MelodyVAE(input_dim=_INPUT_DIM, seq_len=_MAX_SEQ_LEN, config=training_config)
    state = torch.load(_CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded checkpoint: {_CHECKPOINT}\n")

    for pair_idx, (stem_a, stem_b, desc) in enumerate(_PAIRS, start=1):
        print(f"=== Pair {pair_idx}: {desc} ===")

        path_a = _DATA_DIR / f"{stem_a}.json"
        path_b = _DATA_DIR / f"{stem_b}.json"

        if not path_a.exists():
            print(f"  SKIP: {path_a} not found")
            continue
        if not path_b.exists():
            print(f"  SKIP: {path_b} not found")
            continue

        melody_a = load_melody(path_a)
        melody_b = load_melody(path_b)
        tempo_a = melody_a.tempo
        tempo_b = melody_b.tempo

        print(f"  A: {melody_a.title}  (tempo={tempo_a}, "
              f"mood={melody_a.analysis.mood}, energy={melody_a.analysis.energy})")
        print(f"  B: {melody_b.title}  (tempo={tempo_b}, "
              f"mood={melody_b.analysis.mood}, energy={melody_b.analysis.energy})")

        # Encode both melodies to their latent means
        with torch.no_grad():
            notes_a = pad_or_truncate(encode_notes(melody_a), _MAX_SEQ_LEN).unsqueeze(0)
            notes_b = pad_or_truncate(encode_notes(melody_b), _MAX_SEQ_LEN).unsqueeze(0)
            mu_a, _ = model.encoder(notes_a)
            mu_b, _ = model.encoder(notes_b)
            z1 = mu_a.squeeze(0)  # (latent_dim,)
            z2 = mu_b.squeeze(0)

        latent_distance = (z1 - z2).norm().item()
        endpoint_sim = _cosine_similarity(z1, z2)
        print(f"  Latent distance: {latent_distance:.4f}  Cosine similarity: {endpoint_sim:.4f}")

        # Interpolate _STEPS steps between z1 and z2
        decoded_steps = interpolate(model, z1, z2, _STEPS)

        # Render + score each step
        smoothness = _smoothness_score(decoded_steps)

        print(f"  {'Step':>5}  {'t':>5}  {'Sim-to-next':>12}  {'WAV'}")
        for step_idx, decoded in enumerate(decoded_steps):
            t_val = step_idx / max(_STEPS - 1, 1)
            # Interpolate tempo linearly for a natural feel
            step_tempo = int(tempo_a + t_val * (tempo_b - tempo_a))

            melody_step = _tensor_to_melody(decoded, tempo=step_tempo)

            wav_name = f"pair_{pair_idx}_step_{step_idx:02d}.wav"
            wav_path = _AUDIO_DIR / wav_name
            render_audio(melody_step, wav_path)

            sim_str = f"{smoothness[step_idx]:.4f}" if step_idx < len(smoothness) else "     —"
            print(f"  {step_idx:>5}  {t_val:.3f}  {sim_str:>12}  {wav_path.name}")

        # Overall smoothness assessment
        if smoothness:
            avg_sim = sum(smoothness) / len(smoothness)
            min_sim = min(smoothness)
            print(f"\n  Transition quality:")
            print(f"    avg step-sim = {avg_sim:.4f}  min = {min_sim:.4f}")
            if min_sim > 0.90:
                verdict = "SMOOTH — interpolation transitions cleanly"
            elif min_sim > 0.70:
                verdict = "MODERATE — some roughness in mid-transition"
            else:
                verdict = "COLLAPSE — mid-point diverges from both endpoints"
            print(f"    Verdict: {verdict}")
        print()

    print(f"Audio files written to: {_AUDIO_DIR.resolve()}")


if __name__ == "__main__":
    main()

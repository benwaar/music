#!/usr/bin/env bash
# train_wgan.sh — WGAN-GP chunked training with checkpoint resume.
#
# Trains in ~1-hour blocks. Between each block:
#   - Generates sample spectrograms
#   - Converts one sample to audio via Griffin-Lim vocoder
#   - Displays the spectrogram (opens Preview)
#   - Plays the audio with afplay
#   - Asks whether to continue
#
# Usage:
#   ./scripts/train_wgan.sh [--resume PATH] [--chunk-epochs N]
#
# Options:
#   --resume PATH          Path to a checkpoint .pt file to resume from.
#   --chunk-epochs N       Epochs per training chunk (default: 20).
#   --data-dir PATH        Spectrogram data root (default: _data/segments).
#   --checkpoint-dir PATH  Checkpoint directory (default: checkpoints/wgan).
#   --total-epochs N       Stop after this many total epochs (default: unlimited).
#   --n-critic N           Critic steps per generator step (default: 5).
#   --lambda-gp F          Gradient penalty weight (default: 10.0).
#   --no-interact          Run all chunks without asking to continue (CI / overnight).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV="$PROJECT_ROOT/.venv/bin/activate"

source "$VENV"

# ---------- defaults ----------
RESUME=""
CHUNK_EPOCHS=20
DATA_DIR="$PROJECT_ROOT/_data/segments"
CHECKPOINT_DIR="$PROJECT_ROOT/checkpoints/wgan"
TOTAL_EPOCHS=0  # 0 = unlimited
N_CRITIC=5
LAMBDA_GP=10.0
INTERACT=true

# ---------- arg parsing ----------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --resume)          RESUME="$2";           shift 2 ;;
        --chunk-epochs)    CHUNK_EPOCHS="$2";     shift 2 ;;
        --data-dir)        DATA_DIR="$2";         shift 2 ;;
        --checkpoint-dir)  CHECKPOINT_DIR="$2";   shift 2 ;;
        --total-epochs)    TOTAL_EPOCHS="$2";     shift 2 ;;
        --n-critic)        N_CRITIC="$2";         shift 2 ;;
        --lambda-gp)       LAMBDA_GP="$2";        shift 2 ;;
        --no-interact)     INTERACT=false;        shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

mkdir -p "$CHECKPOINT_DIR"

echo "=== WGAN-GP — chunked training ==="
echo "  data-dir:       $DATA_DIR"
echo "  checkpoint-dir: $CHECKPOINT_DIR"
echo "  chunk-epochs:   $CHUNK_EPOCHS"
echo "  n-critic:       $N_CRITIC"
echo "  lambda-gp:      $LAMBDA_GP"
echo "  total-epochs:   ${TOTAL_EPOCHS:-unlimited}"
echo ""

CHUNK=0
CURRENT_RESUME="$RESUME"

# Auto-detect latest checkpoint if no explicit --resume given.
if [[ -z "$CURRENT_RESUME" ]]; then
    LATEST=$(ls -t "$CHECKPOINT_DIR"/wgan_epoch_*.pt 2>/dev/null | head -1 || true)
    if [[ -n "$LATEST" ]]; then
        CURRENT_RESUME="$LATEST"
        echo "Auto-resuming from: $LATEST"
    fi
fi

while true; do
    CHUNK=$((CHUNK + 1))
    echo "--- Chunk $CHUNK (${CHUNK_EPOCHS} epochs) ---"

    # Build --resume flag if we have a checkpoint.
    RESUME_FLAG=""
    if [[ -n "$CURRENT_RESUME" ]]; then
        RESUME_FLAG="--resume $CURRENT_RESUME"
    fi

    # Train one chunk.
    caffeinate -dims python -u -m bloom.models.train_wgan \
        --data-dir "$DATA_DIR" \
        --checkpoint-dir "$CHECKPOINT_DIR" \
        --epochs "$CHUNK_EPOCHS" \
        --n-critic "$N_CRITIC" \
        --lambda-gp "$LAMBDA_GP" \
        --save-every 5 \
        --sample-every "$CHUNK_EPOCHS" \
        --n-samples 4 \
        $RESUME_FLAG

    # Find the latest checkpoint.
    LATEST_CKPT=$(ls -t "$CHECKPOINT_DIR"/wgan_epoch_*.pt 2>/dev/null | head -1 || true)
    if [[ -z "$LATEST_CKPT" ]]; then
        echo "Warning: no checkpoint found after chunk $CHUNK"
    else
        CURRENT_RESUME="$LATEST_CKPT"
        echo "Latest checkpoint: $LATEST_CKPT"
    fi

    # ---------- sample playback ----------
    SAMPLES_DIR="$CHECKPOINT_DIR/samples"
    LATEST_SAMPLE=$(ls -t "$SAMPLES_DIR"/sample_epoch*.pt 2>/dev/null | head -1 || true)

    if [[ -n "$LATEST_SAMPLE" ]]; then
        echo "Converting sample to audio: $LATEST_SAMPLE"

        AUDIO_OUT="$CHECKPOINT_DIR/samples/latest_sample.wav"
        PLOT_OUT="$CHECKPOINT_DIR/samples/latest_sample.png"

        # Convert spectrogram tensor → audio + save spectrogram plot.
        python - <<PYEOF
import sys
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, "$PROJECT_ROOT")
from bloom.data.vocoder import spectrogram_to_audio, save_audio

sample_path = Path("$LATEST_SAMPLE")
audio_out = Path("$AUDIO_OUT")
plot_out = Path("$PLOT_OUT")

spec = torch.load(sample_path, map_location="cpu", weights_only=False)
# spec shape: (1, 128, 128) — use placeholder normalisation stats
spec_np = spec.squeeze(0).numpy()  # (128, 128)

# Try to load metadata for real normalisation stats.
import json
meta_path = Path("$DATA_DIR") / "metadata.json"
if meta_path.exists():
    with open(meta_path) as f:
        meta = json.load(f)
    global_min = meta["normalisation"]["min"]
    global_max = meta["normalisation"]["max"]
else:
    global_min, global_max = -80.0, 0.0

audio = spectrogram_to_audio(spec_np, global_min=global_min, global_max=global_max)
save_audio(audio, audio_out)
print(f"Audio saved: {audio_out}")

# Save spectrogram as PNG for quick visual.
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(spec_np, origin="lower", aspect="auto", cmap="magma")
    ax.set_title(f"WGAN-GP generated spectrogram — {sample_path.name}")
    ax.set_xlabel("Time frames")
    ax.set_ylabel("Mel bins")
    plt.tight_layout()
    fig.savefig(plot_out, dpi=100)
    plt.close(fig)
    print(f"Plot saved: {plot_out}")
except Exception as e:
    print(f"Plot skipped: {e}")
PYEOF

        # Open spectrogram image.
        if [[ -f "$PLOT_OUT" ]]; then
            open "$PLOT_OUT" || true
        fi

        # Play audio.
        if [[ -f "$AUDIO_OUT" ]]; then
            echo "Playing sample audio…"
            afplay "$AUDIO_OUT" || true
        fi
    else
        echo "No samples found in $SAMPLES_DIR — skipping playback."
    fi

    # ---------- stop check ----------
    if [[ "$TOTAL_EPOCHS" -gt 0 ]]; then
        # Estimate epochs done from checkpoint filename.
        EPOCHS_DONE=$(basename "$CURRENT_RESUME" .pt | grep -oE '[0-9]+$' || echo 0)
        if [[ "$EPOCHS_DONE" -ge "$TOTAL_EPOCHS" ]]; then
            echo "Reached total epochs ($TOTAL_EPOCHS). Done."
            break
        fi
    fi

    if [[ "$INTERACT" == "false" ]]; then
        echo "Non-interactive mode — continuing to next chunk."
        continue
    fi

    echo ""
    read -r -p "Continue training? [Y/n] " REPLY
    REPLY="${REPLY:-Y}"
    if [[ "$REPLY" =~ ^[Nn] ]]; then
        echo "Stopping. Latest checkpoint: $CURRENT_RESUME"
        break
    fi
done

echo ""
echo "=== Done. Final checkpoint: ${CURRENT_RESUME:-none} ==="

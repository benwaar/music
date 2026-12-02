#!/usr/bin/env bash
# train_pix2pix.sh — Pix2pix chunked training with checkpoint resume.
#
# Trains in ~1-hour blocks. Between each block:
#   - Generates (source, translated) spectrogram sample pairs
#   - Saves side-by-side PNG plots (source | translated)
#   - Plays a Griffin-Lim reconstruction of the translated spectrogram
#   - Asks whether to continue
#
# PAIRED DATA REQUIRED
# --------------------
# Pix2pix needs paired spectrograms: same musical content rendered through
# two different chip emulators. Data must be at:
#
#   data/paired_spectrograms/
#     metadata_paired.json        ← pairs index
#     sid/track001_000.wav        ← source chip segments
#     mod/track001_000.wav        ← target chip segments (same stems)
#
# If you don't have paired data yet:
#
#   1. Find stems present in both sid/ and mod/ under _data/segments/:
#          python - <<'EOF'
#          from pathlib import Path
#          sid = {f.stem for f in Path("_data/segments/sid").glob("*.wav")}
#          mod = {f.stem for f in Path("_data/segments/mod").glob("*.wav")}
#          print(f"Shared stems: {len(sid & mod)}")
#          EOF
#
#   2. If shared stems exist, build paired metadata:
#          python -c "
#          from pathlib import Path
#          from bloom.data.paired import build_paired_metadata
#          build_paired_metadata(Path('_data/segments'), 'sid', 'mod')
#          " && mkdir -p data/paired_spectrograms && \
#          cp -r _data/segments/sid _data/segments/mod \
#               _data/segments/metadata_paired.json \
#               data/paired_spectrograms/
#
#   3. If no shared stems exist, you need to render the same tracks through
#      both emulators at the same timestamps. See bloom/data/paired.py
#      module docstring for a full guide.
#
# Usage:
#   ./scripts/train_pix2pix.sh [options]
#
# Options:
#   --resume PATH          Path to a checkpoint .pt file to resume from.
#   --chunk-epochs N       Epochs per training chunk (default: 20).
#   --data-dir PATH        Paired spectrogram data root (default: data/paired_spectrograms).
#   --checkpoint-dir PATH  Checkpoint directory (default: checkpoints/pix2pix).
#   --total-epochs N       Stop after this many total epochs (default: unlimited).
#   --source-chip NAME     Source chip type (default: sid).
#   --target-chip NAME     Target chip type (default: mod).
#   --lambda-l1 F          L1 reconstruction loss weight (default: 100.0).
#   --batch-size N         Batch size (default: 1 — pix2pix paper default).
#   --no-interact          Run all chunks without pausing (CI / overnight).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV="$PROJECT_ROOT/.venv/bin/activate"

source "$VENV"

# ---------- defaults ----------
RESUME=""
CHUNK_EPOCHS=20
DATA_DIR="$PROJECT_ROOT/data/paired_spectrograms"
CHECKPOINT_DIR="$PROJECT_ROOT/checkpoints/pix2pix"
TOTAL_EPOCHS=0  # 0 = unlimited
SOURCE_CHIP="sid"
TARGET_CHIP="mod"
LAMBDA_L1="100.0"
BATCH_SIZE=1
INTERACT=true

# ---------- arg parsing ----------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --resume)          RESUME="$2";           shift 2 ;;
        --chunk-epochs)    CHUNK_EPOCHS="$2";     shift 2 ;;
        --data-dir)        DATA_DIR="$2";         shift 2 ;;
        --checkpoint-dir)  CHECKPOINT_DIR="$2";   shift 2 ;;
        --total-epochs)    TOTAL_EPOCHS="$2";     shift 2 ;;
        --source-chip)     SOURCE_CHIP="$2";      shift 2 ;;
        --target-chip)     TARGET_CHIP="$2";      shift 2 ;;
        --lambda-l1)       LAMBDA_L1="$2";        shift 2 ;;
        --batch-size)      BATCH_SIZE="$2";       shift 2 ;;
        --no-interact)     INTERACT=false;        shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

mkdir -p "$CHECKPOINT_DIR"

echo "=== Pix2pix — chunked training ==="
echo "  data-dir:       $DATA_DIR"
echo "  checkpoint-dir: $CHECKPOINT_DIR"
echo "  source-chip:    $SOURCE_CHIP  →  target-chip: $TARGET_CHIP"
echo "  chunk-epochs:   $CHUNK_EPOCHS"
echo "  lambda-l1:      $LAMBDA_L1"
echo "  batch-size:     $BATCH_SIZE"
echo "  total-epochs:   ${TOTAL_EPOCHS:-unlimited}"
echo ""

CHUNK=0
CURRENT_RESUME="$RESUME"

# Auto-detect latest checkpoint if no explicit --resume given.
if [[ -z "$CURRENT_RESUME" ]]; then
    LATEST=$(ls -t "$CHECKPOINT_DIR"/pix2pix_epoch_*.pt 2>/dev/null | head -1 || true)
    if [[ -n "$LATEST" ]]; then
        CURRENT_RESUME="$LATEST"
        echo "Auto-resuming from: $LATEST"
    fi
fi

while true; do
    CHUNK=$((CHUNK + 1))
    echo "--- Chunk $CHUNK (${CHUNK_EPOCHS} epochs) ---"

    RESUME_FLAG=""
    if [[ -n "$CURRENT_RESUME" ]]; then
        RESUME_FLAG="--resume $CURRENT_RESUME"
    fi

    # Train one chunk.
    caffeinate -dims python -u -m bloom.models.train_pix2pix \
        --data-dir "$DATA_DIR" \
        --checkpoint-dir "$CHECKPOINT_DIR" \
        --epochs "$CHUNK_EPOCHS" \
        --source-chip "$SOURCE_CHIP" \
        --target-chip "$TARGET_CHIP" \
        --lambda-l1 "$LAMBDA_L1" \
        --batch-size "$BATCH_SIZE" \
        --save-every 5 \
        --sample-every "$CHUNK_EPOCHS" \
        --n-samples 4 \
        $RESUME_FLAG

    # Find the latest checkpoint.
    LATEST_CKPT=$(ls -t "$CHECKPOINT_DIR"/pix2pix_epoch_*.pt 2>/dev/null | head -1 || true)
    if [[ -z "$LATEST_CKPT" ]]; then
        echo "Warning: no checkpoint found after chunk $CHUNK"
    else
        CURRENT_RESUME="$LATEST_CKPT"
        echo "Latest checkpoint: $LATEST_CKPT"
    fi

    # ---------- sample playback ----------
    SAMPLES_DIR="$CHECKPOINT_DIR/samples"
    # Find the two most recent pair files (they come in source/translated pairs).
    LATEST_PAIR=$(ls -t "$SAMPLES_DIR"/pair_epoch*.pt 2>/dev/null | head -1 || true)

    if [[ -n "$LATEST_PAIR" ]]; then
        echo "Visualising sample pair: $LATEST_PAIR"

        PLOT_OUT="$CHECKPOINT_DIR/samples/latest_pair.png"
        AUDIO_OUT="$CHECKPOINT_DIR/samples/latest_translated.wav"

        python - <<PYEOF
import sys
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, "$PROJECT_ROOT")

pair_path = Path("$LATEST_PAIR")
plot_out = Path("$PLOT_OUT")
audio_out = Path("$AUDIO_OUT")

# pair shape: (2, 1, 128, 128) — [source, translated]
pair = torch.load(pair_path, map_location="cpu", weights_only=False)
source_spec = pair[0, 0].numpy()       # (128, 128)
translated_spec = pair[1, 0].numpy()   # (128, 128)

# Try to load normalisation stats.
import json
meta_path = Path("$DATA_DIR") / "metadata_paired.json"
if meta_path.exists():
    with open(meta_path) as f:
        meta = json.load(f)
    global_min = meta["normalisation"]["min"]
    global_max = meta["normalisation"]["max"]
else:
    global_min, global_max = -80.0, 0.0

# Side-by-side plot: source | translated
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, spec, label in zip(
        axes,
        [source_spec, translated_spec],
        ["Source ($SOURCE_CHIP)", "Translated → $TARGET_CHIP"],
    ):
        ax.imshow(spec, origin="lower", aspect="auto", cmap="magma",
                  vmin=-1, vmax=1)
        ax.set_title(label)
        ax.set_xlabel("Time frames")
        ax.set_ylabel("Mel bins")
    plt.suptitle(f"Pix2pix — {pair_path.name}")
    plt.tight_layout()
    fig.savefig(plot_out, dpi=100)
    plt.close(fig)
    print(f"Plot saved: {plot_out}")
except Exception as e:
    print(f"Plot skipped: {e}")

# Reconstruct audio from translated spectrogram.
try:
    from bloom.data.vocoder import spectrogram_to_audio, save_audio
    audio = spectrogram_to_audio(
        translated_spec, global_min=global_min, global_max=global_max
    )
    save_audio(audio, audio_out)
    print(f"Audio saved: {audio_out}")
except Exception as e:
    print(f"Audio reconstruction skipped: {e}")
PYEOF

        if [[ -f "$PLOT_OUT" ]]; then
            open "$PLOT_OUT" || true
        fi

        if [[ -f "$AUDIO_OUT" ]]; then
            echo "Playing translated audio…"
            afplay "$AUDIO_OUT" || true
        fi
    else
        echo "No sample pairs found in $SAMPLES_DIR — skipping playback."
    fi

    # ---------- stop check ----------
    if [[ "$TOTAL_EPOCHS" -gt 0 ]]; then
        EPOCHS_DONE=$(basename "${CURRENT_RESUME:-.}" .pt | grep -oE '[0-9]+$' || echo 0)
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

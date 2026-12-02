#!/usr/bin/env bash
# Train CycleGAN in supervised chunks — train, sample, review, repeat.
#
# Each chunk trains for CHUNK epochs (~1 hour on MPS), then:
#   1. Generates SID→MOD and MOD→SID samples
#   2. Opens the spectrogram + plays the audio
#   3. Asks "Continue?" — hit Enter for yes, n to stop
#
# Resumes automatically from the latest checkpoint.
#
# Usage:
#   ./scripts/train_cyclegan.sh           # 5-epoch chunks, 40 total
#   ./scripts/train_cyclegan.sh 20        # 5-epoch chunks, 20 total

set -euo pipefail
cd "$(dirname "$0")/.."

source .venv/bin/activate
mkdir -p checkpoints/cyclegan

CHUNK=5
TOTAL=${1:-40}
BATCH_SIZE=4
DATA=_data/segments
CKPT_DIR=checkpoints/cyclegan
CHIP_A=sid
CHIP_B=mod

completed=0
resume_flag=""

# Find latest checkpoint and resume from it.
latest=$(ls -1t "$CKPT_DIR"/cyclegan_epoch_*.pt 2>/dev/null | head -1 || true)
if [ -n "$latest" ]; then
    completed=$(python -c "import torch; print(torch.load('$latest', map_location='cpu', weights_only=False)['epoch'] + 1)")
    resume_flag="--resume $latest"
    echo "Resuming from: $latest (epoch $completed)"
fi

if [ "$completed" -ge "$TOTAL" ]; then
    echo "Already at $completed epochs (target: $TOTAL). Nothing to do."
    exit 0
fi

while [ "$completed" -lt "$TOTAL" ]; do
    target=$((completed + CHUNK))
    if [ "$target" -gt "$TOTAL" ]; then
        target=$TOTAL
    fi

    echo ""
    echo "============================================================"
    echo "  CycleGAN: Training epochs $((completed + 1)) – $target of $TOTAL"
    echo "  Domains: $CHIP_A ↔ $CHIP_B"
    echo "============================================================"
    echo ""

    caffeinate -dims python -u -m bloom.models.train_cyclegan \
        --data-dir "$DATA" \
        --checkpoint-dir "$CKPT_DIR" \
        --epochs "$((target - completed))" \
        --batch-size "$BATCH_SIZE" \
        --chip-a "$CHIP_A" \
        --chip-b "$CHIP_B" \
        --save-every "$CHUNK" \
        --sample-every "$CHUNK" \
        --n-samples 3 \
        $resume_flag

    completed=$target
    ckpt="$CKPT_DIR/cyclegan_epoch_$(printf '%04d' $completed).pt"

    if [ ! -f "$ckpt" ]; then
        echo "ERROR: Expected checkpoint $ckpt not found."
        exit 1
    fi

    resume_flag="--resume $ckpt"

    # Generate samples.
    echo ""
    echo "--- Generating samples from epoch $completed ---"
    sample_dir="$CKPT_DIR/samples"
    mkdir -p "$sample_dir"

    python -u -c "
import torch, json
from pathlib import Path
from bloom.models.cyclegan import Generator
from bloom.data.spectrograms import SpectrogramDataset
from bloom.data.vocoder import spectrogram_to_audio, save_audio

ckpt = torch.load('$ckpt', map_location='cpu', weights_only=False)
g_ab, g_ba = Generator(), Generator()
g_ab.load_state_dict(ckpt['g_ab_state'])
g_ba.load_state_dict(ckpt['g_ba_state'])
g_ab.eval(); g_ba.eval()

meta_path = Path('$DATA/metadata.json')
gmin, gmax = -80.0, 0.0
if meta_path.exists():
    m = json.loads(meta_path.read_text())
    gmin, gmax = m['normalisation']['min'], m['normalisation']['max']

for chip, gen, label in [('$CHIP_A', g_ab, '${CHIP_A}_to_${CHIP_B}'), ('$CHIP_B', g_ba, '${CHIP_B}_to_${CHIP_A}')]:
    ds = SpectrogramDataset(Path('$DATA'), split='val', chip_filter=[chip], target_frames=128)
    if len(ds) == 0: continue
    spec, _ = ds[0]
    with torch.no_grad():
        fake = gen(spec.unsqueeze(0)).squeeze()

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].imshow(spec.squeeze().numpy(), origin='lower', aspect='auto', cmap='magma')
    axes[0].set_title(f'{chip.upper()} (real)')
    axes[1].imshow(fake.numpy(), origin='lower', aspect='auto', cmap='magma')
    axes[1].set_title(f'{label} (epoch $completed)')
    plt.tight_layout()
    png = Path('$sample_dir') / f'{label}_epoch_{$completed}.png'
    fig.savefig(png, dpi=100); plt.close(fig)
    print(f'  Plot: {png}')

    wav = Path('$sample_dir') / f'{label}_epoch_{$completed}.wav'
    audio = spectrogram_to_audio(fake.numpy(), global_min=gmin, global_max=gmax)
    save_audio(audio, wav)
    print(f'  Audio: {wav}')
"

    # Show spectrogram + play audio (macOS).
    PLOT=$(ls -1t "$sample_dir"/*_epoch_${completed}.png 2>/dev/null | head -1 || true)
    if [ -n "$PLOT" ]; then
        open "$PLOT" || true
    fi

    AFPLAY_PID=""
    WAV=$(ls -1t "$sample_dir"/*_epoch_${completed}.wav 2>/dev/null | head -1 || true)
    if [ -n "$WAV" ]; then
        afplay "$WAV" &
        AFPLAY_PID=$!
    fi

    # Done?
    if [ "$completed" -ge "$TOTAL" ]; then
        echo ""
        echo "=== Reached $TOTAL epochs. Done! ==="
        break
    fi

    # Ask to continue.
    echo ""
    echo "------------------------------------------------------------"
    echo "  Epoch $completed / $TOTAL"
    echo "  Checkpoint: $ckpt"
    echo "  Samples:    $sample_dir/"
    echo "  Next chunk: epochs $((completed + 1)) – $((completed + CHUNK))"
    echo "------------------------------------------------------------"
    echo ""
    read -rp "Continue? [Y/n] " answer

    # Stop audio if still playing.
    [ -n "$AFPLAY_PID" ] && kill "$AFPLAY_PID" 2>/dev/null || true

    case "$answer" in
        [nN]*)
            echo "Stopped at epoch $completed. Run again to resume."
            exit 0
            ;;
    esac
done

echo ""
echo "Final checkpoint: $ckpt"
echo "All samples in: $sample_dir/"

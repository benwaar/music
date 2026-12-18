---
name: train
description: "Run a bloom training script in supervised chunks — train, sample, review, repeat. Usage: /train <vanilla_gan|wgan|pix2pix|cyclegan> [total_epochs]"
---

# /train — Chunked training

Same pattern as drift: long runs go in chunks, with a review between each.
Scripts resume from the latest checkpoint automatically.

1. Map the argument to `scripts/train_<name>.sh`. If unclear, list the scripts and ask.
2. Check data exists: `./run.sh python scripts/verify_data.py`. Stop if not.
3. Read the script header for chunk size (`CHUNK`) and usage.
4. The scripts are interactive (they ask "Continue?" after each chunk), so print the command for the user to run:
   `./scripts/train_<name>.sh [total_epochs]`
5. When the user reports back, review the chunk:
   - latest checkpoint in `checkpoints/`
   - loss trend (stalled, diverging, collapsing?)
   - generated samples
6. Recommend: continue, stop, or change settings. One line + the choice.
7. Repeat from step 4 until the target epochs are reached.
8. At the end, note results in `LOG.md`.

Never run a multi-hour script in the foreground. If it fails, explain before fixing.

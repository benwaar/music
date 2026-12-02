# Phase 4 — Model Checkpointing

## What it is

A checkpoint is a snapshot of a trained model's weights saved to disk. It lets you pause training, resume it later, share the trained model, and load it into separate scripts (inference, evaluation, generation) without retraining. PyTorch checkpoints are typically `.pt` or `.pth` files — they're just serialised Python dictionaries written with `torch.save`.

## Two ways to save

**Save the whole model (don't):**
```python
torch.save(model, "model.pt")
# Problem: couples the file to the exact class definition at save time.
# If you refactor MelodyVAE, the file won't load.
```

**Save state_dict (do):**
```python
torch.save(model.state_dict(), "vae_latest.pt")
```

`state_dict()` returns a plain `OrderedDict` mapping parameter name strings to tensors — just numbers, no class coupling. To restore, you create a fresh model instance and load the weights into it.

## How it works in this project

**Saving** (in `train_vae.py`):
```python
if train_metrics.total_loss < best_loss:
    best_loss = train_metrics.total_loss
    best_epoch = epoch
    torch.save(model.state_dict(), _CHECKPOINT_DIR / "vae_latest.pt")
```

The checkpoint file is overwritten each time a new best is found. Only one file is kept — `vae_latest.pt` always holds the best-seen weights.

**Loading** (in `visualise_latent.py`, `reconstruction.py`, `interpolate.py`, `generate_samples.py`):
```python
model = MelodyVAE(
    input_dim=_INPUT_DIM,
    seq_len=_DATA_CONFIG.max_seq_len,
    config=_TRAINING_CONFIG,
)
state = torch.load(_CHECKPOINT, map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.eval()
```

Three things to notice:

1. **Architecture must match.** The model is constructed with the exact same `latent_dim`, `hidden_dim`, and `seq_len` as during training. If these differ, `load_state_dict` raises a shape mismatch error.

2. **`map_location="cpu"`** forces weights onto CPU regardless of where they were trained. Essential for inference on a machine without a GPU, or when you want reproducible behaviour across machines.

3. **`weights_only=True`** tells `torch.load` to refuse to unpickle arbitrary Python objects — only tensors. This is a security hardening flag: a `.pt` file from an untrusted source could otherwise execute arbitrary code on load.

4. **`model.eval()`** switches off dropout and batch-norm train-mode. Always call it before inference — forgetting it gives non-deterministic outputs.

## What doesn't go in the checkpoint

The `state_dict` holds *only* the model weights — not the optimizer state, not the training config, not the loss history. That's intentional for inference scripts. If you need to resume training (not just inference), save the optimizer state too:

```python
torch.save({
    "epoch": epoch,
    "model_state": model.state_dict(),
    "optimizer_state": optimizer.state_dict(),
    "best_loss": best_loss,
}, "checkpoint_full.pt")
```

This project saves weights-only because all post-training scripts only need the model for inference.

## Comparison to alternatives

| Approach | Use case |
|---|---|
| `state_dict` only | Inference, sharing, deployment — most common |
| Full checkpoint dict | Resume training from a specific epoch |
| `torch.jit.save` | TorchScript export for C++ inference runtimes |
| ONNX export | Cross-framework deployment (not used here) |

## Key takeaways

- Always save `state_dict`, never the whole model object.
- Loading requires recreating the architecture first — model class + exact same hyperparameters.
- Use `weights_only=True` on `torch.load` as a habit.
- Call `model.eval()` immediately after loading for inference.
- Save the checkpoint inside the best-epoch check, not at the end of training.

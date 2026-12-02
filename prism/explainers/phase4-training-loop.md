# Phase 4 — Training Loop Patterns

## What it is

A training loop is the outer control structure that repeatedly passes data through a model, computes a loss, and updates the weights via backpropagation. The pattern looks simple but has several decisions that affect whether training converges cleanly or not: how data is batched and shuffled, how validation is separated from training, how progress is tracked, and when to stop.

## How it works in this project

`scripts/train_vae.py` implements the full loop:

```python
for epoch in range(config.training.epochs):
    # Training pass — model.train() mode, gradients enabled
    train_metrics = train_epoch(model, loader, optimizer, config.training, epoch)

    # Validation pass — model.eval() mode, no_grad context
    model.eval()
    with torch.no_grad():
        for notes, _labels in val_loader:
            recon, mu, log_var = model(notes)
            _, r, k = model.loss_components(notes, recon, mu, log_var)
            val_total += (r + config.training.kl_weight * k).item()
    model.train()
```

Key decisions made here:

**Train/val split.** 90% of melodies go to training, 10% to validation (`train_ratio=0.9`). The split happens once before the loop using `train_val_split`. Validation data never touches the optimizer — it only measures whether the model generalises.

**Shuffle training data.** `DataLoader(..., shuffle=True)` randomises the order of batches each epoch. This prevents the model from memorising the order of examples and reduces gradient variance across epochs.

**Separate DataLoaders.** Two loaders: one for training (shuffle=True), one for val (shuffle=False). Val order doesn't matter for metrics, and keeping it fixed makes epoch-to-epoch comparisons stable.

**Batch size.** 16 melodies per batch. Each `train_epoch` call iterates over all batches, averaging the loss. The optimizer step happens per batch, not per epoch.

**Tracking best epoch.** The script compares each epoch's training loss against the running best:

```python
if train_metrics.total_loss < best_loss:
    best_loss = train_metrics.total_loss
    best_epoch = epoch
    torch.save(model.state_dict(), _CHECKPOINT_DIR / "vae_latest.pt")
```

The checkpoint is only written when a new best is reached — so `vae_latest.pt` always holds the best weights seen so far, not just the final epoch's weights.

**Loss curves saved.** Both `train_history` and `val_history` are written to `_data/reports/training.json` with per-epoch recon/kl/total. This lets you plot overfitting: if val loss rises while train loss falls, the model is memorising the training set.

## Two losses to watch

The VAE has two components:
- **Reconstruction loss** — how accurately the decoder reproduces the input. Should decrease steadily.
- **KL loss** — how close the encoder's distribution is to N(0,1). Often rises early then stabilises as the model balances compression vs reconstruction.

A healthy run sees total loss fall over all epochs. A KL weight of 1.0 gives both terms equal influence. Setting it lower (e.g. 0.1) gives the model more freedom to encode — useful when reconstruction quality matters more than a smooth latent space.

## Comparison to alternatives

| Pattern | Used here? | Why / why not |
|---|---|---|
| Early stopping | No | 50 epochs is cheap; best-epoch tracking gives the same protection |
| Learning rate scheduling | No | Fixed Adam LR at 1e-3 — simple enough for a small corpus |
| Gradient clipping | No | No exploding gradients observed |
| Batch normalisation | No | Small model, small corpus — LayerNorm or nothing |
| `model.eval()` for val | Yes | Disables dropout/batchnorm train-mode behaviour |

## Key takeaways

- Always separate train and val loaders; never let validation data touch the optimizer.
- Shuffle training data; don't shuffle validation.
- Save on best training loss, not last epoch — the final epoch may have overfit.
- Two-loss VAE training: watch reconstruction fall early, KL stabilise later.
- Save full loss curves, not just final metrics — the shape tells you as much as the numbers.

# Phase 2 — GRU (Gated Recurrent Unit)

## What it is

A GRU is a type of recurrent neural network designed for sequential data. Where a plain RNN forgets earlier inputs quickly, a GRU has two **gates** — reset and update — that learn *what to remember* and *what to discard* at each step. It is simpler than an LSTM (one fewer gate, no cell state) but handles most sequence lengths well.

For melody modelling this matters: a note's meaning depends on context. A `C4` at step 1 is different from a `C4` at step 8 after a rising line. The GRU carries forward a hidden state that accumulates that context across the whole sequence.

---

## How it works in this project

Prism uses GRUs in both the encoder and decoder (`prism/models/vae.py`).

**Encoder GRU** — reads the full note sequence, left to right, and returns a single summary hidden state:

```python
self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)

# In forward():
_, h = self.gru(x)   # x: (batch, seq_len, 2)  →  h: (1, batch, hidden_dim)
h = h.squeeze(0)     # (batch, hidden_dim)
```

The `_` output is the per-step hidden states (not used here). `h` is the final state — a single vector summarising the whole melody. That gets projected to `mu` and `log_var`.

**Decoder GRU** — runs in the opposite direction: starts from a latent vector `z`, which initialises the hidden state, then unfolds a sequence of zeros to reconstruct the notes step by step:

```python
h = self.fc_hidden(z).unsqueeze(0)          # init hidden state from z
inp = torch.zeros(batch, seq_len, output_dim)
out, _ = self.gru(inp, h)                   # unfold
result = self.fc_out(out)                   # project to note space
```

The zeros input is deliberate — the whole reconstruction is driven by the hidden state seeded from `z`, not from the previous output. This is a "free-running" decoder; the model must encode everything it needs into `z`.

---

## Comparison to alternatives

| Architecture | Strength | Weakness |
|-------------|----------|----------|
| Plain RNN | Simple | Vanishing gradients — forgets early steps |
| **GRU** | Good memory, fast | No cell state — slightly less expressive than LSTM |
| LSTM | Most expressive | More parameters, slower to train |
| Transformer | Long-range attention | Needs more data, overkill for 59 melodies |

For short melodies (8–32 notes) with a small dataset, GRU is the right balance — better than a plain RNN, cheaper than an LSTM.

---

## Key takeaways

- GRU gates (reset, update) let the network learn *which history to keep*, solving the vanishing gradient problem of plain RNNs.
- The encoder GRU reduces a variable-length sequence to one fixed-size vector (the final hidden state).
- The decoder GRU seeds its hidden state from `z` and unfolds a sequence — no teacher-forcing needed for this architecture.
- `batch_first=True` means tensors are `(batch, seq, features)`, matching the rest of PyTorch conventions in this project.
- GRU is a good default for melody-length sequences; consider a Transformer if the dataset grows significantly.

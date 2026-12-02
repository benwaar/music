# Phase 1 — PyTorch Dataset: Serving Data to a Model

## What a Dataset does

A PyTorch `Dataset` is the interface between your data and the training loop. It answers two questions:

1. **How many items?** → `__len__`
2. **Give me item N** → `__getitem__`

The training loop never loads files, encodes notes, or pads sequences — it just asks the Dataset for items by index. All the data preparation happens once at construction time.

---

## MelodyDataset

```python
class MelodyDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, melodies: list[Melody], config: DataConfig) -> None:
        self._notes = [
            pad_or_truncate(encode_notes(m), config.max_seq_len) for m in melodies
        ]
        self._labels = [encode_analysis(m.analysis) for m in melodies]

    def __len__(self) -> int:
        return len(self._notes)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._notes[idx], self._labels[idx]
```

Construction takes a list of validated `Melody` objects (from Pydantic) and a `DataConfig`. It encodes everything up front and caches the tensors.

Each `__getitem__` returns a `(notes_tensor, labels_tensor)` pair:
- `notes_tensor`: shape `(max_seq_len, 2)` — the padded/truncated note sequence
- `labels_tensor`: shape `(vocab_size,)` — the multi-hot analysis vector

---

## Why cache at construction?

Encoding 59 melodies is fast (< 1 second). But during training, `__getitem__` is called thousands of times — once per item per epoch. Re-encoding on every access would waste compute for identical results.

The tradeoff: memory vs. speed. With 59 melodies at `(128, 2)` floats each, the cached tensors are ~60 KB total. Trivial. For a dataset with millions of items you'd encode on the fly or use memory-mapped files.

---

## Train/val split

```python
def train_val_split(dataset, config):
    n_train = int(len(dataset) * config.train_ratio)
    n_val = len(dataset) - n_train
    generator = torch.Generator().manual_seed(config.seed)
    return random_split(dataset, [n_train, n_val], generator=generator)
```

`random_split` creates two `Subset` views — they don't copy data, just hold index lists into the original Dataset.

**Seeded generator** means the same split every time. This matters for reproducibility: if you compare two models, they must train on the same data. Without a seed, `random_split` shuffles differently each run and your comparison is confounded.

**Train ratio of 0.8** means 80% training, 20% validation. With 59 melodies: 47 train, 12 val. The validation set is never seen during training — it's only used to check if the model generalises.

---

## From Dataset to training

The Dataset doesn't know about batches, shuffling, or parallelism. That's the DataLoader's job (Phase 2):

```
Dataset  →  DataLoader  →  Training Loop
(items)     (batches)      (gradient updates)
```

The Dataset says "here's item 7". The DataLoader says "here are items [7, 23, 1, 45] stacked into a batch tensor". The training loop runs the batch through the model and computes loss.

This separation means you can swap the Dataset (different data format, different encoding) without touching the training loop, or swap the DataLoader (different batch size, different sampler) without touching the Dataset.

---

## The full pipeline

```
JSON files
  ↓  load_melodies()
list[Melody]  (Pydantic validated)
  ↓  MelodyDataset(melodies, config)
Dataset  (cached tensors)
  ↓  train_val_split(dataset, config)
(train_subset, val_subset)
  ↓  DataLoader  [Phase 2]
Batched tensors  →  Model
```

Each arrow is a clean boundary. The loader doesn't know about tensors. The encoder doesn't know about batches. The Dataset doesn't know about gradient descent. Each component does one thing.

---

## Key takeaways

- **Dataset = index-based access to encoded data.** `__len__` + `__getitem__` is the whole interface.
- **Cache when cheap, encode on-the-fly when large.** 59 melodies fit in memory easily; millions wouldn't.
- **Seeded splits for reproducibility.** Same seed → same train/val partition → comparable experiments.
- **Separation of concerns:** Dataset (what), DataLoader (how much at once), training loop (what to do with it).

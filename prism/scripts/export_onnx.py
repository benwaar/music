"""Export Prism encoder + cross-modal head to ONNX for browser inference.

Combines the GRU encoder (melody → latent mu) and CrossModalHead (mu → visual)
into a single model. Also generates melodies.js and stats.js for the browser demo.

Usage:
    ./run.sh python scripts/export_onnx.py

Outputs:
    docs/prism/prism.onnx    — combined model (inlined weights for WASM)
    docs/prism/melodies.js   — curated demo melodies as JS array
    docs/prism/stats.js      — per-column min/max for contrast-stretch
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from torch import Tensor

sys.path.insert(0, str(Path(__file__).parent.parent))

from prism.data.encoder import encode_notes, pad_or_truncate
from prism.data.loader import load_melodies
from prism.models.cross_modal import CrossModalHead
from prism.models.vae import MelodyEncoder, MelodyVAE
from prism.schemas.config import TrainingConfig
from prism.schemas.visual import CrossModalConfig

_DATA_DIR = Path("_data/melodies/imported")
_VAE_CKPT = Path("_data/checkpoints/vae_latest.pt")
_CM_CKPT = Path("_data/checkpoints/cross_modal_latest.pt")
_DOCS_DIR = Path(__file__).parent.parent.parent / "docs" / "prism"

_INPUT_DIM = 2
_MAX_SEQ_LEN = 128
_DEMO_COUNT = 30


class PrismInference(nn.Module):
    """Combined encoder + cross-modal head for single-call browser inference."""

    def __init__(self, encoder: MelodyEncoder, head: CrossModalHead) -> None:
        super().__init__()
        self.gru = encoder.gru
        self.fc_mu = encoder.fc_mu
        self.head = head

    def forward(self, x: Tensor) -> Tensor:
        _, h = self.gru(x)
        h = h.squeeze(0)
        mu = self.fc_mu(h)
        return self.head(mu)


def _select_demo_melodies(all_melodies, count):
    """Select a diverse subset for the browser demo."""
    random.seed(42)
    if len(all_melodies) <= count:
        return all_melodies
    return random.sample(all_melodies, count)


def _melody_to_dict(m):
    return {
        "title": m.title,
        "tempo": m.tempo,
        "analysis": {
            "mood": m.analysis.mood,
            "style": m.analysis.style,
            "energy": m.analysis.energy,
            "movement": m.analysis.movement,
            "character": m.analysis.character,
            "imagery": m.analysis.imagery,
            "rhythm": m.analysis.rhythm,
        },
        "notes": [{"note": n.note, "beats": n.beats} for n in m.notes],
    }


def main() -> None:
    _DOCS_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = _DOCS_DIR / "prism.onnx"

    vae_cfg = TrainingConfig(latent_dim=32, hidden_dim=128)
    cm_cfg = CrossModalConfig(hidden_dims=[64, 32], latent_dim=32, visual_dim=5)

    vae = MelodyVAE(input_dim=_INPUT_DIM, seq_len=_MAX_SEQ_LEN, config=vae_cfg)
    vae.load_state_dict(torch.load(_VAE_CKPT, weights_only=True, map_location="cpu"))
    vae.eval()

    head = CrossModalHead(cm_cfg)
    head.load_state_dict(torch.load(_CM_CKPT, weights_only=True, map_location="cpu"))
    head.eval()

    model = PrismInference(vae.encoder, head)
    model.eval()

    dummy = torch.zeros(1, _MAX_SEQ_LEN, _INPUT_DIM)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        opset_version=18,
        input_names=["melody"],
        output_names=["visual"],
        dynamic_axes={
            "melody": {0: "batch_size"},
            "visual": {0: "batch_size"},
        },
    )

    proto = onnx.load(str(onnx_path))
    onnx.save(proto, str(onnx_path), save_as_external_data=False)
    sidecar = onnx_path.with_suffix(".onnx.data")
    if sidecar.exists():
        sidecar.unlink()

    session = ort.InferenceSession(str(onnx_path))
    out = session.run(None, {"melody": dummy.numpy()})[0]
    assert out.shape == (1, 5), f"Unexpected output shape: {out.shape}"
    print(f"Exported: {onnx_path}")
    print(f"Input:    {session.get_inputs()[0].shape}")
    print(f"Output:   {session.get_outputs()[0].shape}")

    # --- Generate melodies.js and stats.js ---
    all_melodies = load_melodies(_DATA_DIR)
    demo_melodies = _select_demo_melodies(all_melodies, _DEMO_COUNT)
    demo_melodies.sort(key=lambda m: m.title)

    tensors = [pad_or_truncate(encode_notes(m), _MAX_SEQ_LEN) for m in demo_melodies]
    batch = torch.stack(tensors)
    with torch.no_grad():
        preds = model(batch).numpy()

    col_min = preds.min(axis=0).tolist()
    col_max = preds.max(axis=0).tolist()

    stats_js = f"export const STATS = {{\n  min: {json.dumps(col_min)},\n  max: {json.dumps(col_max)},\n}};\n"
    (_DOCS_DIR / "stats.js").write_text(stats_js)
    print(f"Stats:    {_DOCS_DIR / 'stats.js'}")

    melody_dicts = [_melody_to_dict(m) for m in demo_melodies]
    melodies_js = f"export const MELODIES = {json.dumps(melody_dicts, indent=2)};\n"
    (_DOCS_DIR / "melodies.js").write_text(melodies_js)
    print(f"Melodies: {_DOCS_DIR / 'melodies.js'} ({len(demo_melodies)} melodies)")

    size_kb = onnx_path.stat().st_size / 1024
    print(f"Model size: {size_kb:.0f} KB")


if __name__ == "__main__":
    main()

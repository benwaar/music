"""Import XMIDI sample and compare quality against the synthetic corpus.

Usage:
    ./run.sh python scripts/import_xmidi.py

Reads from _data/xmidi_sample/, converts to our JSON schema, scores each
melody, then compares against the existing synthetic melodies in data/melodies/.

Outputs:
  _data/melodies/imported/   — one JSON per imported melody
  _data/reports/import_quality.json — comparison report
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from prism.data.midi_import import import_xmidi_batch
from prism.data.music_theory import MelodyScore, score_melody
from prism.schemas.melody import Melody

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent
_SAMPLE_DIR = _ROOT / "_data" / "xmidi_sample"
_IMPORTED_DIR = _ROOT / "_data" / "melodies" / "imported"
_REPORTS_DIR = _ROOT / "_data" / "reports"
_SYNTHETIC_DIR = _ROOT / "data" / "melodies"

# ---------------------------------------------------------------------------
# XMIDI emotion → analysis field mapping
# Keys: exact emotion token from filename (case-sensitive as parsed)
# Values: subset of Analysis fields to populate
# ---------------------------------------------------------------------------
_LABEL_MAP: dict[str, dict[str, str | None]] = {
    "Happy": {
        "mood": "happy",
        "energy": "high",
        "character": "bright",
    },
    "Sad": {
        "mood": "melancholic",
        "energy": "low",
        "character": "tender",
    },
    "Angry": {
        "mood": "tense",
        "energy": "high",
        "character": "fierce",
    },
    "Relaxed": {
        "mood": "peaceful",
        "energy": "low",
        "character": "calm",
    },
    "Fearful": {
        "mood": "uneasy",
        "energy": "medium",
        "character": "dark",
    },
    "Disgusted": {
        "mood": "uneasy",
        "energy": "medium",
        "character": "dark",
    },
    "Surprised": {
        "mood": "curious",
        "energy": "high",
        "character": "bright",
    },
}


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def _field_stats(scores: list[float]) -> dict[str, float]:
    """Return mean, median, min, max for a list of floats."""
    if not scores:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(statistics.mean(scores), 4),
        "median": round(statistics.median(scores), 4),
        "min": round(min(scores), 4),
        "max": round(max(scores), 4),
    }


def _corpus_stats(melody_scores: list[MelodyScore]) -> dict[str, Any]:
    """Aggregate stats across a list of MelodyScore objects."""
    return {
        "count": len(melody_scores),
        "overall_score": _field_stats([s.overall_score for s in melody_scores]),
        "key_coherence": _field_stats([s.key_coherence for s in melody_scores]),
        "rhythm_regularity": _field_stats([s.rhythm_regularity for s in melody_scores]),
        "large_leap_fraction": _field_stats([s.large_leap_fraction for s in melody_scores]),
        "flag_large_leaps_pct": round(
            100.0 * sum(1 for s in melody_scores if s.flag_large_leaps) / max(len(melody_scores), 1),
            1,
        ),
        "in_singable_range_pct": round(
            100.0 * sum(1 for s in melody_scores if s.in_singable_range) / max(len(melody_scores), 1),
            1,
        ),
    }


# ---------------------------------------------------------------------------
# Step: import XMIDI sample
# ---------------------------------------------------------------------------

def step_import(skip_existing: bool) -> list[Melody]:
    """Convert XMIDI MIDI files to Melody JSON and save to _data/melodies/imported/."""
    if not _SAMPLE_DIR.exists() or not any(_SAMPLE_DIR.iterdir()):
        raise FileNotFoundError(
            f"Sample dir is empty: {_SAMPLE_DIR}\n"
            "Run scripts/download_xmidi.py first."
        )

    existing: list[Melody] = []

    if skip_existing and _IMPORTED_DIR.exists():
        existing_jsons = list(_IMPORTED_DIR.glob("*.json"))
        if existing_jsons:
            print(f"[skip] {len(existing_jsons)} imported JSONs already exist — loading them")
            for jpath in sorted(existing_jsons):
                try:
                    existing.append(Melody.model_validate_json(jpath.read_text()))
                except Exception as exc:
                    print(f"  [warn] Failed to reload {jpath.name}: {exc}")
            return existing

    print(f"[import] Converting XMIDI sample from {_SAMPLE_DIR}")
    melodies = import_xmidi_batch(_SAMPLE_DIR, label_map=_LABEL_MAP)
    print(f"[import] Converted {len(melodies)} melodies")

    _IMPORTED_DIR.mkdir(parents=True, exist_ok=True)
    for melody in melodies:
        safe_title = melody.title.replace("/", "-").replace(" ", "_")[:80]
        out_path = _IMPORTED_DIR / f"{safe_title}.json"
        out_path.write_text(melody.model_dump_json(indent=2))

    print(f"[import] Saved to {_IMPORTED_DIR}")
    return melodies


# ---------------------------------------------------------------------------
# Step: score imported melodies
# ---------------------------------------------------------------------------

def step_score_imported(melodies: list[Melody]) -> list[MelodyScore]:
    """Run score_melody on every imported melody."""
    print(f"[score] Scoring {len(melodies)} imported melodies…")
    scores: list[MelodyScore] = []
    for melody in melodies:
        try:
            scores.append(score_melody(melody))
        except Exception as exc:
            print(f"  [warn] Scoring failed for '{melody.title}': {exc}")
    print(f"[score] Done — {len(scores)} scored")
    return scores


# ---------------------------------------------------------------------------
# Step: score synthetic corpus
# ---------------------------------------------------------------------------

def step_score_synthetic() -> list[MelodyScore]:
    """Load and score all JSON melodies from data/melodies/."""
    json_files = sorted(_SYNTHETIC_DIR.glob("*.json"))
    print(f"[synthetic] Found {len(json_files)} synthetic melody files")

    scores: list[MelodyScore] = []
    for jpath in json_files:
        try:
            melody = Melody.model_validate_json(jpath.read_text())
            scores.append(score_melody(melody))
        except Exception as exc:
            print(f"  [warn] Skipping {jpath.name}: {exc}")

    print(f"[synthetic] Scored {len(scores)} melodies")
    return scores


# ---------------------------------------------------------------------------
# Step: write comparison report
# ---------------------------------------------------------------------------

def step_report(
    imported_scores: list[MelodyScore],
    synthetic_scores: list[MelodyScore],
) -> None:
    """Write JSON report and print human-readable comparison."""
    imported_stats = _corpus_stats(imported_scores)
    synthetic_stats = _corpus_stats(synthetic_scores)

    report: dict[str, Any] = {
        "imported": imported_stats,
        "synthetic": synthetic_stats,
        "comparison": {
            "overall_score_delta": round(
                imported_stats["overall_score"]["mean"] - synthetic_stats["overall_score"]["mean"], 4
            ),
            "key_coherence_delta": round(
                imported_stats["key_coherence"]["mean"] - synthetic_stats["key_coherence"]["mean"], 4
            ),
            "rhythm_regularity_delta": round(
                imported_stats["rhythm_regularity"]["mean"] - synthetic_stats["rhythm_regularity"]["mean"], 4
            ),
        },
    }

    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = _REPORTS_DIR / "import_quality.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\n[report] Written to {report_path}")

    # Human-readable output
    print("\n" + "=" * 60)
    print("  QUALITY COMPARISON: Imported vs Synthetic")
    print("=" * 60)

    checks = [
        ("Overall score",       "overall_score"),
        ("Key coherence",       "key_coherence"),
        ("Rhythm regularity",   "rhythm_regularity"),
        ("Large leap fraction", "large_leap_fraction"),
    ]

    header = f"{'Check':<24} {'Imported':>10} {'Synthetic':>10} {'Delta':>10}"
    print(header)
    print("-" * 60)

    for label, key in checks:
        imp_mean = imported_stats[key]["mean"]
        syn_mean = synthetic_stats[key]["mean"]
        delta = imp_mean - syn_mean
        sign = "+" if delta >= 0 else ""
        print(f"{label:<24} {imp_mean:>10.4f} {syn_mean:>10.4f} {sign}{delta:>9.4f}")

    print("-" * 60)
    print(
        f"{'Singable range %':<24} "
        f"{imported_stats['in_singable_range_pct']:>9.1f}% "
        f"{synthetic_stats['in_singable_range_pct']:>9.1f}%"
    )
    print(
        f"{'Large leaps flagged %':<24} "
        f"{imported_stats['flag_large_leaps_pct']:>9.1f}% "
        f"{synthetic_stats['flag_large_leaps_pct']:>9.1f}%"
    )
    print("-" * 60)
    print(f"{'Sample size':<24} {imported_stats['count']:>10} {synthetic_stats['count']:>10}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Import XMIDI sample and compare quality")
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="Re-import even if output JSONs already exist",
    )
    args = parser.parse_args()
    skip_existing = not args.no_skip

    imported_melodies = step_import(skip_existing)
    imported_scores = step_score_imported(imported_melodies)
    synthetic_scores = step_score_synthetic()
    step_report(imported_scores, synthetic_scores)

    print("\n[done] Import and quality comparison complete.")


if __name__ == "__main__":
    main()

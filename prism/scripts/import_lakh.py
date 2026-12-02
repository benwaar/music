"""Import Lakh MIDI sample and compare quality against the synthetic corpus.

Usage:
    ./run.sh python scripts/import_lakh.py

Reads from _data/lakh_sample/, converts to our JSON schema, scores each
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

from prism.data.midi_import import midi_to_melody
from prism.data.music_theory import MelodyScore, score_melody
from prism.schemas.melody import Analysis, Melody

_ROOT = Path(__file__).resolve().parent.parent
_SAMPLE_DIR = _ROOT / "_data" / "lakh_sample"
_IMPORTED_DIR = _ROOT / "_data" / "melodies" / "imported"
_REPORTS_DIR = _ROOT / "_data" / "reports"
_SYNTHETIC_DIR = _ROOT / "data" / "melodies"

_DEFAULT_ANALYSIS = Analysis(mood="unknown")


def _field_stats(scores: list[float]) -> dict[str, float]:
    if not scores:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(statistics.mean(scores), 4),
        "median": round(statistics.median(scores), 4),
        "min": round(min(scores), 4),
        "max": round(max(scores), 4),
    }


def _corpus_stats(melody_scores: list[MelodyScore]) -> dict[str, Any]:
    return {
        "count": len(melody_scores),
        "overall_score": _field_stats([s.overall_score for s in melody_scores]),
        "key_coherence": _field_stats([s.key_coherence for s in melody_scores]),
        "rhythm_regularity": _field_stats([s.rhythm_regularity for s in melody_scores]),
        "large_leap_fraction": _field_stats([s.large_leap_fraction for s in melody_scores]),
        "flag_large_leaps_pct": round(
            100.0 * sum(1 for s in melody_scores if s.flag_large_leaps) / max(len(melody_scores), 1), 1
        ),
        "in_singable_range_pct": round(
            100.0 * sum(1 for s in melody_scores if s.in_singable_range) / max(len(melody_scores), 1), 1
        ),
    }


def step_import(skip_existing: bool) -> list[Melody]:
    if not _SAMPLE_DIR.exists() or not any(_SAMPLE_DIR.glob("*.mid")):
        raise FileNotFoundError(
            f"Sample dir is empty: {_SAMPLE_DIR}\nRun scripts/download_lakh.py first."
        )

    if skip_existing and _IMPORTED_DIR.exists():
        existing_jsons = list(_IMPORTED_DIR.glob("*.json"))
        if existing_jsons:
            print(f"[skip] {len(existing_jsons)} imported JSONs already exist — loading")
            melodies: list[Melody] = []
            for jpath in sorted(existing_jsons):
                try:
                    melodies.append(Melody.model_validate_json(jpath.read_text()))
                except Exception as exc:
                    print(f"  [warn] {jpath.name}: {exc}")
            return melodies

    midi_files = sorted(_SAMPLE_DIR.glob("*.mid"))
    print(f"[import] Converting {len(midi_files)} MIDI files...")

    melodies = []
    failed = 0
    for mf in midi_files:
        title = mf.stem.replace("_", " / ", 1).replace("_", " ")
        try:
            melody = midi_to_melody(mf, title=title, analysis=_DEFAULT_ANALYSIS)
            if len(melody.notes) >= 4:
                melodies.append(melody)
        except Exception:
            failed += 1

    print(f"[import] {len(melodies)} converted, {failed} failed")

    _IMPORTED_DIR.mkdir(parents=True, exist_ok=True)
    for melody in melodies:
        safe = melody.title.replace("/", "-").replace(" ", "_")[:80]
        out = _IMPORTED_DIR / f"{safe}.json"
        out.write_text(melody.model_dump_json(indent=2))

    print(f"[import] Saved to {_IMPORTED_DIR}")
    return melodies


def step_score(melodies: list[Melody], label: str) -> list[MelodyScore]:
    print(f"[score] Scoring {len(melodies)} {label} melodies...")
    scores: list[MelodyScore] = []
    for m in melodies:
        try:
            scores.append(score_melody(m))
        except Exception:
            pass
    print(f"[score] {len(scores)} scored")
    return scores


def step_score_synthetic() -> list[MelodyScore]:
    json_files = sorted(_SYNTHETIC_DIR.glob("*.json"))
    print(f"[synthetic] {len(json_files)} files")
    scores: list[MelodyScore] = []
    for jpath in json_files:
        try:
            m = Melody.model_validate_json(jpath.read_text())
            scores.append(score_melody(m))
        except Exception:
            pass
    print(f"[synthetic] {len(scores)} scored")
    return scores


def step_report(imported: list[MelodyScore], synthetic: list[MelodyScore]) -> None:
    imp_stats = _corpus_stats(imported)
    syn_stats = _corpus_stats(synthetic)

    report: dict[str, Any] = {
        "imported": imp_stats,
        "synthetic": syn_stats,
        "comparison": {
            "overall_score_delta": round(imp_stats["overall_score"]["mean"] - syn_stats["overall_score"]["mean"], 4),
            "key_coherence_delta": round(imp_stats["key_coherence"]["mean"] - syn_stats["key_coherence"]["mean"], 4),
            "rhythm_regularity_delta": round(
                imp_stats["rhythm_regularity"]["mean"] - syn_stats["rhythm_regularity"]["mean"], 4
            ),
        },
    }

    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = _REPORTS_DIR / "import_quality.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\n[report] Written to {path}")

    print("\n" + "=" * 60)
    print("  QUALITY COMPARISON: Imported (Lakh) vs Synthetic")
    print("=" * 60)

    checks = [
        ("Overall score", "overall_score"),
        ("Key coherence", "key_coherence"),
        ("Rhythm regularity", "rhythm_regularity"),
        ("Large leap fraction", "large_leap_fraction"),
    ]

    print(f"{'Check':<24} {'Imported':>10} {'Synthetic':>10} {'Delta':>10}")
    print("-" * 60)

    for label, key in checks:
        imp = imp_stats[key]["mean"]
        syn = syn_stats[key]["mean"]
        delta = imp - syn
        sign = "+" if delta >= 0 else ""
        print(f"{label:<24} {imp:>10.4f} {syn:>10.4f} {sign}{delta:>9.4f}")

    print("-" * 60)
    print(f"{'Singable range %':<24} {imp_stats['in_singable_range_pct']:>9.1f}% {syn_stats['in_singable_range_pct']:>9.1f}%")
    print(f"{'Large leaps flagged %':<24} {imp_stats['flag_large_leaps_pct']:>9.1f}% {syn_stats['flag_large_leaps_pct']:>9.1f}%")
    print("-" * 60)
    print(f"{'Sample size':<24} {imp_stats['count']:>10} {syn_stats['count']:>10}")
    print("=" * 60)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Import Lakh MIDI sample and compare quality")
    parser.add_argument("--no-skip", action="store_true")
    args = parser.parse_args()

    imported = step_import(not args.no_skip)
    imp_scores = step_score(imported, "imported")
    syn_scores = step_score_synthetic()
    step_report(imp_scores, syn_scores)


if __name__ == "__main__":
    main()

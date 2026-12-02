"""Corpus quality report — score all synthetic melodies with the music theory validator.

Usage:
    ./run.sh python scripts/corpus_quality.py

Output:
    _data/reports/corpus_quality.json  — machine-readable report
    stdout                             — human-readable summary
"""

import json
import statistics
from pathlib import Path

from prism.data.loader import load_melodies
from prism.data.music_theory import score_melody, MelodyScore


MELODIES_DIR = Path("_data/melodies/imported")
REPORTS_DIR = Path("_data/reports")
REPORT_PATH = REPORTS_DIR / "corpus_quality.json"

# Score threshold below which a melody is considered "low quality"
LOW_QUALITY_THRESHOLD = 0.5


def _score_to_dict(score: MelodyScore) -> dict:
    return {
        "title": score.title,
        "overall_score": round(score.overall_score, 4),
        "key_name": score.key_name,
        "mode": score.mode,
        "tonal_clarity": round(score.tonal_clarity, 4),
        "proportion_inscale": round(score.proportion_inscale, 4),
        "stepwise_motion": round(score.stepwise_motion, 4),
        "pitch_range": score.pitch_range,
        "mean_pitch": round(score.mean_pitch, 2),
        "note_density": round(score.note_density, 4),
        "npvi": round(score.npvi, 4),
    }


def _summary_stats(scores: list[MelodyScore]) -> dict:
    overall = [s.overall_score for s in scores]
    return {
        "count": len(overall),
        "mean": round(statistics.mean(overall), 4),
        "median": round(statistics.median(overall), 4),
        "min": round(min(overall), 4),
        "max": round(max(overall), 4),
        "stdev": round(statistics.stdev(overall), 4) if len(overall) > 1 else 0.0,
        "below_threshold": sum(1 for v in overall if v < LOW_QUALITY_THRESHOLD),
    }


def _check_failures(scores: list[MelodyScore]) -> dict:
    """Count how often each melodic dimension falls below threshold."""
    return {
        "low_proportion_inscale_lt_0_5": sum(1 for s in scores if s.proportion_inscale < 0.5),
        "low_stepwise_motion_lt_0_5": sum(1 for s in scores if s.stepwise_motion < 0.5),
        "pitch_range_gt_24": sum(1 for s in scores if s.pitch_range > 24),
        "high_npvi_gt_50": sum(1 for s in scores if s.npvi > 50),
    }


def _print_summary(scores: list[MelodyScore], stats: dict, failures: dict, bottom10: list[dict]) -> None:
    n = stats["count"]
    print(f"\n=== Prism Corpus Quality Report ===")
    print(f"Melodies scored: {n}")
    print(f"Overall score   mean={stats['mean']:.3f}  median={stats['median']:.3f}  "
          f"min={stats['min']:.3f}  max={stats['max']:.3f}  stdev={stats['stdev']:.3f}")
    print(f"Below {LOW_QUALITY_THRESHOLD:.1f} threshold: {stats['below_threshold']}/{n} "
          f"({100*stats['below_threshold']/max(n,1):.0f}%)")

    print("\n--- Per-check failure rates ---")
    for check, count in failures.items():
        print(f"  {check:<40} {count:>3}/{n} ({100*count/max(n,1):.0f}%)")

    print("\n--- Bottom 10 (worst overall score) ---")
    for i, row in enumerate(bottom10, 1):
        flags = []
        if row["proportion_inscale"] < 0.5:
            flags.append("key")
        if row["stepwise_motion"] < 0.5:
            flags.append("leaps")
        if row["pitch_range"] > 24:
            flags.append("range")
        if row["npvi"] > 50:
            flags.append("rhythm")
        flag_str = f"  [{', '.join(flags)}]" if flags else ""
        print(f"  {i:>2}. {row['overall_score']:.3f}  {row['title'][:50]}{flag_str}")

    # Trainability recommendation
    good_pct = 100 * (n - stats["below_threshold"]) / max(n, 1)
    print("\n--- Recommendation ---")
    if good_pct >= 80:
        print(f"  TRAINABLE — {good_pct:.0f}% of corpus above {LOW_QUALITY_THRESHOLD:.1f} threshold.")
    elif good_pct >= 60:
        print(f"  MARGINAL — {good_pct:.0f}% above threshold. Consider filtering low-quality melodies.")
    else:
        print(f"  NOT RECOMMENDED — only {good_pct:.0f}% above threshold. Corpus needs improvement.")
    print()


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    melodies = load_melodies(MELODIES_DIR)
    if not melodies:
        print(f"No melodies found in {MELODIES_DIR}")
        return

    scores = [score_melody(m) for m in melodies]
    scores_sorted = sorted(scores, key=lambda s: s.overall_score)
    bottom10 = [_score_to_dict(s) for s in scores_sorted[:10]]
    stats = _summary_stats(scores)
    failures = _check_failures(scores)

    report = {
        "summary": stats,
        "check_failures": failures,
        "bottom_10": bottom10,
        "per_melody": [_score_to_dict(s) for s in scores_sorted],
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2))
    print(f"Report written to {REPORT_PATH}")

    _print_summary(scores, stats, failures, bottom10)


if __name__ == "__main__":
    main()

"""Label all imported Lakh melodies with auto-derived perceptual labels.

Loads from _data/melodies/imported/, auto-labels each melody using
melody-features heuristics, writes back to the same directory, and prints
a distribution summary for each label field.
"""

import json
import logging
from collections import Counter
from pathlib import Path

from prism.data.auto_label import auto_label
from prism.data.loader import load_melody
from prism.schemas.melody import Melody

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "_data" / "melodies" / "imported"

LABEL_FIELDS = ["mood", "energy", "movement", "character", "imagery", "rhythm"]


def save_melody(melody: Melody, path: Path) -> None:
    path.write_text(melody.model_dump_json(indent=2))


def print_distribution(labelled: list[Melody]) -> None:
    print(f"\n--- Label distribution across {len(labelled)} melodies ---\n")
    for field in LABEL_FIELDS:
        counts: Counter[str] = Counter()
        for m in labelled:
            val = getattr(m.analysis, field)
            if val is not None:
                counts[val] += 1
        print(f"  {field}:")
        for label, count in counts.most_common():
            pct = 100 * count / len(labelled)
            print(f"    {label:<20} {count:>5}  ({pct:.1f}%)")
        print()


def main() -> None:
    paths = sorted(DATA_DIR.glob("*.json"))
    logger.info("Found %d melodies in %s", len(paths), DATA_DIR)

    labelled: list[Melody] = []
    errors = 0

    for path in paths:
        try:
            melody = load_melody(path)
            annotated = auto_label(melody)
            save_melody(annotated, path)
            labelled.append(annotated)
        except Exception as exc:
            logger.warning("Skipping %s: %s", path.name, exc)
            errors += 1

    logger.info("Labelled %d melodies (%d errors)", len(labelled), errors)
    print_distribution(labelled)


if __name__ == "__main__":
    main()

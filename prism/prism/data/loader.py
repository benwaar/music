import logging
from pathlib import Path

from pydantic import ValidationError

from prism.schemas.melody import Melody

logger = logging.getLogger(__name__)


def load_melody(path: Path) -> Melody:
    """Load and validate a single melody JSON file."""
    return Melody.model_validate_json(path.read_text())


def load_melodies(data_dir: Path) -> list[Melody]:
    """Load all *.json from directory, skip invalid files with logging.warning."""
    melodies: list[Melody] = []
    for path in sorted(data_dir.glob("*.json")):
        try:
            melodies.append(load_melody(path))
        except (ValidationError, ValueError) as exc:
            logger.warning("Skipping %s: %s", path.name, exc)
    return melodies

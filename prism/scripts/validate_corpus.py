import sys
from pathlib import Path
from statistics import mean

from prism.schemas.melody import Melody


def main() -> None:
    melodies_dir = Path(__file__).parent.parent / "data" / "melodies"
    files = sorted(f for f in melodies_dir.iterdir() if f.suffix == ".json")

    valid: list[Melody] = []
    invalid: list[tuple[str, str]] = []

    for f in files:
        try:
            melody = Melody.model_validate_json(f.read_text())
            valid.append(melody)
        except Exception as exc:
            invalid.append((f.name, str(exc)))

    total = len(files)
    print(f"Total files : {total}")
    print(f"Valid       : {len(valid)}")
    print(f"Invalid     : {len(invalid)}")

    if invalid:
        print("\nInvalid files:")
        for name, err in invalid:
            print(f"  {name}: {err}")

    if not valid:
        print("No valid melodies — aborting.")
        sys.exit(1)

    tempos = [m.tempo for m in valid]
    print(f"\nTempo range : {min(tempos)} – {max(tempos)} BPM")

    note_counts = [len(m.notes) for m in valid]
    print(f"Notes range : {min(note_counts)} – {max(note_counts)} (mean {mean(note_counts):.1f})")

    fields = ["mood", "style", "energy", "movement", "character", "imagery", "rhythm"]
    print("\nPer-dimension coverage:")
    failures: list[str] = []

    for field in fields:
        values: list[str] = []
        for m in valid:
            v = getattr(m.analysis, field, None)
            if v is not None:
                values.append(v)
        unique = sorted(set(values))
        count = len(values)
        print(f"  {field:10s}: {count} melodies, {len(unique)} unique values")
        for u in unique:
            print(f"    - {u}")
        if count < 3:
            failures.append(f"{field} has only {count} melodies (need 3+)")

    print()

    if len(valid) < 50:
        failures.append(f"Only {len(valid)} valid melodies (need 50+)")

    if failures:
        print("VALIDATION FAILED:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)

    print("Validation passed.")


if __name__ == "__main__":
    main()

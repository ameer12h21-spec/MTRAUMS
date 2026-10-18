r"""Grade the shipped uniform colour rules against the labelled dataset.

`app/uniform.py` refuses a black shirt and calls it `wrong_colour`. That is only
fair if the rule still accepts the examples the detector was trained to accept,
so every rule is replayed here over the real labelled boxes and the pass rate per
class is printed. A class that falls below `--min-pass` is a rule to loosen, not a
student to reject.

    .venv\Scripts\python.exe scripts\check_uniform_rules.py
    .venv\Scripts\python.exe scripts\check_uniform_rules.py --min-pass 90
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.uniform import COLOUR_RULES, check_colour, read_colour  # noqa: E402

DATASET = ROOT / "datasets" / "uniform"
SPLITS = ("train", "valid", "test")


def index_to_name() -> list[str]:
    text = (DATASET / "data.yaml").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.strip().startswith("names:"):
            raw = line.strip()[len("names:"):].strip().strip("[]")
            return [item.strip().strip("'\"") for item in raw.split(",") if item.strip()]
    raise SystemExit("datasets/uniform/data.yaml has no `names:` list.")


def pixel_box(image, centre_x, centre_y, width, height):
    rows, columns = image.shape[:2]
    return (int((centre_x - width / 2) * columns), int((centre_y - height / 2) * rows),
            int((centre_x + width / 2) * columns), int((centre_y + height / 2) * rows))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-pass", type=float, default=85.0,
                        help="smallest acceptance percentage a class may have (default 85)")
    args = parser.parse_args()

    if not DATASET.is_dir():
        print(f"Dataset not found: {DATASET}")
        return 1

    names = index_to_name()
    passed: dict[str, int] = {name: 0 for name in names}
    total: dict[str, int] = {name: 0 for name in names}
    misses: dict[str, list[str]] = {name: [] for name in names}

    for split in SPLITS:
        images, labels = DATASET / split / "images", DATASET / split / "labels"
        if not labels.is_dir():
            continue
        for label_file in sorted(labels.glob("*.txt")):
            image_path = next((images / f"{label_file.stem}{suffix}"
                               for suffix in (".jpg", ".jpeg", ".png", ".webp")
                               if (images / f"{label_file.stem}{suffix}").is_file()), None)
            if image_path is None:
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue

            # One pass per file: read every box, then grade the dark items against
            # the shirt of the same frame, exactly as the live pipeline does.
            readings: dict[str, tuple] = {}
            for line in label_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                try:
                    index = int(parts[0])
                    centre_x, centre_y, width, height = (float(value) for value in parts[1:5])
                except (ValueError, IndexError):
                    continue
                if not 0 <= index < len(names):
                    continue
                name = names[index]
                box = pixel_box(image, centre_x, centre_y, width, height)
                reading = read_colour(image, box, COLOUR_RULES[name].centre_strip)
                if reading is None:
                    continue
                # Keep the largest box per class: it is the item, not a second sleeve.
                area = (box[2] - box[0]) * (box[3] - box[1])
                if name not in readings or area > readings[name][2]:
                    readings[name] = (reading, box, area)

            shirt = readings.get("uniform_shirt")
            for name, (reading, _box, _area) in readings.items():
                rule = COLOUR_RULES.get(name)
                if rule is None:
                    continue
                total[name] += 1
                if check_colour(rule, reading, shirt[0].value if shirt else None):
                    passed[name] += 1
                elif len(misses[name]) < 3:
                    misses[name].append(f"{image_path.name}: {reading.colour} "
                                         f"(hue {reading.hue:.0f} sat {reading.saturation:.0f} "
                                         f"val {reading.value:.0f})")

    print(f"Label order from data.yaml: {names}\n")
    print(f"{'class':24s} {'checked':>8s} {'pass':>6s} {'rate':>7s}  expected")
    print("-" * 78)
    worst = 100.0
    failed = []
    for name in names:
        if not total[name]:
            print(f"{name:24s} {0:8d}      -       -  (no labelled boxes)")
            continue
        rate = 100 * passed[name] / total[name]
        worst = min(worst, rate)
        rule = COLOUR_RULES.get(name)
        expected = rule.expected if rule else "-"
        print(f"{name:24s} {total[name]:8d} {passed[name]:6d} {rate:6.1f}%  {expected}")
        if rate < args.min_pass:
            failed.append(name)

    for name in failed:
        print(f"\n{name} rejects its own training data; examples it turned down:")
        for detail in misses[name]:
            print(f"  {detail}")

    if failed:
        print(f"\nFAIL: {', '.join(failed)} accept less than {args.min_pass:.0f}% of their own class.")
        print("Loosen the rule in app/uniform.py; a colour rule that rejects the uniform")
        print("it was trained on will reject students, not enforce discipline.")
        return 1
    print(f"\nPASS: every rule accepts at least {args.min_pass:.0f}% of its own labelled class "
          f"(worst {worst:.1f}%).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

r"""Measure the colour of every uniform class straight from the labelled dataset.

The YOLO detector learns object *categories*, not colours: a black formal shirt is
still a `uniform_shirt` to it. Enforcing a colour rule therefore needs a palette,
and the only trustworthy source for that palette is the data the model was trained
on. This script reads the YOLO label files in datasets/uniform, samples the pixels
inside each box, and reports the dominant colour per class with its spread.

    .venv\Scripts\python.exe scripts\measure_uniform_palette.py
    .venv\Scripts\python.exe scripts\measure_uniform_palette.py --json

The JSON form is what app/uniform.py can embed, so the colour rule and the
training data can never drift apart silently.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.uniform import SATURATION_FLOOR, VALUE_FLOOR, colour_name, hue_bands  # noqa: E402

DATASET = ROOT / "datasets" / "uniform"
SPLITS = ("train", "valid", "test")


def class_names() -> list[str]:
    """Label index -> class name, taken from the dataset the model was trained on.

    YOLO stores the class name for a label index in the order given by
    ``data.yaml``. ``app/uniform.py`` keeps its own tuple in a different order,
    so indexing that tuple with a label id silently relabels every box.
    """
    text = (DATASET / "data.yaml").read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("names:"):
            raw = line[len("names:"):].strip().strip("[]")
            return [item.strip().strip("'\"") for item in raw.split(",") if item.strip()]
    raise SystemExit("datasets/uniform/data.yaml has no `names:` list.")


def name_colour(hue: float, saturation: float, value: float) -> str:
    """The shipped naming, so this report cannot drift from what the kiosk shows."""
    return colour_name(hue, saturation, value)


def dominant_colour(crop_bgr: np.ndarray) -> tuple[float, float, float] | None:
    """The (hue, saturation, value) reading for one box, or None if it is unreadable.

    The median hue is taken within the busiest hue band rather than over the whole
    box, because red wraps around the 0/180 seam and an arithmetic median of a
    wrapped channel lands in the middle of the garment's *complement*. Pixels that
    are grey or near-black are separated out: a dark shirt is a genuine reading,
    not noise, and the caller needs to know which is which.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    flat = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    chroma = flat[(flat[:, 1] >= SATURATION_FLOOR) & (flat[:, 2] >= VALUE_FLOOR)]
    if len(chroma) < max(20, 0.15 * len(flat)):
        return float(-1), float(np.median(flat[:, 1])), float(np.median(flat[:, 2]))
    best, best_count = None, 0
    for lower, upper, name in hue_bands():
        inside = chroma[(chroma[:, 0] >= lower) & (chroma[:, 0] <= upper)]
        if len(inside) > best_count:
            best, best_count = inside, len(inside)
    if best is None:
        return None
    return (float(np.median(best[:, 0])), float(np.median(best[:, 1])),
            float(np.median(flat[:, 2])))


def box_pixels(image: np.ndarray, label_line: str) -> np.ndarray | None:
    """The pixels inside one YOLO label box, or None if the box is unusable."""
    parts = label_line.split()
    if len(parts) < 5:
        return None
    try:
        centre_x, centre_y, width, height = (float(value) for value in parts[1:5])
    except ValueError:
        return None
    rows, columns = image.shape[:2]
    left = int((centre_x - width / 2) * columns)
    top = int((centre_y - height / 2) * rows)
    right = int((centre_x + width / 2) * columns)
    bottom = int((centre_y + height / 2) * rows)
    left, right = max(0, left), min(columns, right)
    top, bottom = max(0, top), min(rows, bottom)
    if right - left < 4 or bottom - top < 4:
        return None
    crop = image[top:bottom, left:right]

    # Shrink towards the middle: the outer edge of a box routinely catches the
    # background, which would otherwise dominate a small badge.
    margin_y = max(1, int(crop.shape[0] * 0.15))
    margin_x = max(1, int(crop.shape[1] * 0.15))
    return crop[margin_y:crop.shape[0] - margin_y, margin_x:crop.shape[1] - margin_x]


def sample_split(split: str, names: list[str], per_class: dict[str, list]) -> int:
    """Collect one dominant-colour reading per labelled box in a split."""
    images = DATASET / split / "images"
    labels = DATASET / split / "labels"
    if not images.is_dir() or not labels.is_dir():
        return 0
    counted = 0
    for label_file in sorted(labels.glob("*.txt")):
        image_path = next((images / f"{label_file.stem}{suffix}"
                           for suffix in (".jpg", ".jpeg", ".png", ".webp")
                           if (images / f"{label_file.stem}{suffix}").is_file()), None)
        if image_path is None:
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        for line in label_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                index = int(line.split()[0])
            except (ValueError, IndexError):
                continue
            if not 0 <= index < len(names):
                continue
            reading = dominant_colour(box_pixels(image, line))
            if reading is None:
                continue
            per_class[names[index]].append(reading)
            counted += 1
    return counted


def summarise(readings: list[tuple[float, float, float]]) -> dict:
    """How often each colour names a box of this class, with the chromatic detail."""
    votes: dict[str, int] = defaultdict(int)
    for hue, saturation, value in readings:
        votes[name_colour(hue, saturation, value)] += 1
    chromatic = [item for item in readings if item[0] >= 0]
    hues = np.asarray([item[0] for item in chromatic]) if chromatic else np.asarray([0.0])
    ranked = sorted(votes.items(), key=lambda item: -item[1])
    return {
        "samples": len(readings),
        "colours": [{"name": name, "count": count, "share": round(100 * count / len(readings), 1)}
                    for name, count in ranked],
        "dominant": ranked[0][0],
        "dominant_share": round(100 * ranked[0][1] / len(readings), 1),
        "chromatic_share": round(100 * len(chromatic) / len(readings), 1),
        "hue": round(float(np.median(hues)), 1),
        "hue_low": round(float(np.percentile(hues, 10)), 1),
        "hue_high": round(float(np.percentile(hues, 90)), 1),
        "saturation": round(float(np.median([item[1] for item in readings])), 1),
        "saturation_low": round(float(np.percentile([item[1] for item in readings], 10)), 1),
        "saturation_high": round(float(np.percentile([item[1] for item in readings], 90)), 1),
        "value": round(float(np.median([item[2] for item in readings])), 1),
        "value_low": round(float(np.percentile([item[2] for item in readings], 10)), 1),
        "value_high": round(float(np.percentile([item[2] for item in readings], 90)), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit the palette as JSON")
    args = parser.parse_args()

    if not DATASET.is_dir():
        print(f"Dataset not found: {DATASET}")
        return 1

    names = class_names()
    per_class: dict[str, list] = defaultdict(list)
    total = sum(sample_split(split, names, per_class) for split in SPLITS)
    if not total:
        print("No labelled boxes were readable in datasets/uniform.")
        return 1

    palette = {name: summarise(per_class[name]) for name in names if per_class[name]}

    if args.json:
        print(json.dumps(palette, indent=2))
        return 0

    print(f"Sampled {total} labelled boxes across {', '.join(SPLITS)}.")
    print(f"Label index order from data.yaml: {names}\n")
    print(f"{'class':24s} {'n':>4s}  {'dominant':13s} {'share':>6s} {'chrom':>6s} "
          f"{'hue':>5s} {'hue 10-90':>10s} {'sat 10-90':>10s} {'val 10-90':>10s}")
    print("-" * 104)
    for name, stats in palette.items():
        hue_spread = f"{stats['hue_low']:.0f}-{stats['hue_high']:.0f}"
        sat_spread = f"{stats['saturation_low']:.0f}-{stats['saturation_high']:.0f}"
        value_spread = f"{stats['value_low']:.0f}-{stats['value_high']:.0f}"
        print(f"{name:24s} {stats['samples']:4d}  {stats['dominant']:13s} "
              f"{stats['dominant_share']:5.1f}% {stats['chromatic_share']:5.1f}% "
              f"{stats['hue']:5.1f} {hue_spread:>10s} {sat_spread:>10s} {value_spread:>10s}")
        mix = ", ".join(f"{item['name']} {item['share']:.0f}%" for item in stats["colours"][:4])
        print(f"{'':24s} {mix}")

    print("\n`dominant share` is the deciding number. A class that is 90%+ one colour can be")
    print("checked for that colour without rejecting examples the detector was trained to accept.")
    print("A class split across several colours cannot be colour-checked at all - the label,")
    print("not the student, is what is variable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

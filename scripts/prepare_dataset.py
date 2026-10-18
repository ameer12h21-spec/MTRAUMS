"""Normalise the exported uniform dataset so every image is usable.

The Roboflow 'v2i.yolov8' export mixes polygon rows and detection rows inside the
same label file, which Ultralytics rejects as corrupt. This rewrites every label
file as pure YOLO detection boxes (polygon -> bounding box) and drops images with
no remaining objects, so evaluation runs on the whole split instead of a subset.

    .venv\\Scripts\\python.exe scripts\\prepare_dataset.py
"""

from __future__ import annotations

import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "uniform"
SPLITS = ("train", "valid", "test")


def convert_line(parts: list[str]) -> str | None:
    values = [float(part) for part in parts[1:]]
    class_id = parts[0]
    if len(values) == 4:  # already a detection row
        return f"{class_id} {' '.join(f'{value:.6f}' for value in values)}"
    if len(values) >= 6 and len(values) % 2 == 0:  # polygon
        xs, ys = values[0::2], values[1::2]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            return None
        return f"{class_id} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"
    return None


def main() -> int:
    if not DATASET.is_dir():
        print(f"Dataset folder not found: {DATASET}")
        print("Extract datasets/uniform_roboflow_export.zip into datasets/uniform first.")
        return 1

    stats: Counter[str] = Counter()
    for split in SPLITS:
        images = DATASET / split / "images"
        labels = DATASET / split / "labels"
        if not images.is_dir():
            continue
        labels.mkdir(parents=True, exist_ok=True)
        for image in sorted(images.glob("*")):
            if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            label = labels / f"{image.stem}.txt"
            if not label.is_file():
                stats["missing_label"] += 1
                continue
            original = label.read_text().splitlines()
            converted = []
            for line in original:
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    row = convert_line(parts)
                except ValueError:
                    stats["unparsable"] += 1
                    continue
                if row:
                    converted.append(row)
            if not converted:
                stats["empty_after_fix"] += 1
                continue
            was_mixed = any(len(line.split()) > 5 for line in original)
            rewritten = "\n".join(converted) + "\n"
            if rewritten != "".join(f"{line}\n" for line in original if line.strip()):
                label.write_text(rewritten)
                stats["rewrote_polygon" if was_mixed else "rewrote_box"] += 1
            else:
                stats["already_clean"] += 1
        stats[f"{split}_images"] = len(list(images.glob("*")))

    print("Dataset normalisation summary:")
    for key, value in sorted(stats.items()):
        print(f"  {key:24s} {value}")

    print("\nNext: .venv\\Scripts\\python.exe scripts\\evaluate_uniform.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

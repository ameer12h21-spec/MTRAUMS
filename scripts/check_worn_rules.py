r"""Grade the worn-clothing rules against the labelled dataset.

`app/uniform.py` refuses to count a garment it cannot hang off the student it can
see - a tie held up in a hand or a spare uniform on a hanger. That is only fair if
the rule still accepts the clothing that real students in the training photos are
actually wearing, so every labelled box is replayed here behind the face the
detector finds in the same photo and the acceptance rate per class is printed.

    .venv\Scripts\python.exe scripts\check_worn_rules.py
    .venv\Scripts\python.exe scripts\check_worn_rules.py --images 300 --min-pass 90
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.face_engine import FaceEngine  # noqa: E402
from app.uniform import Detection, UNIFORM_CLASSES, associate_worn, _status  # noqa: E402

DATASET = ROOT / "datasets" / "uniform"
SPLITS = ("train", "valid", "test")
BOXES = (".jpg", ".jpeg", ".png", ".webp")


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


def labelled_detections(label_file: Path, names: list[str], image):
    """The largest labelled box per class: the item, not a second sleeve."""
    best: dict[str, Detection] = {}
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            index = int(parts[0])
            centre_x, centre_y, width, height = (float(value) for value in parts[1:5])
        except ValueError:
            continue
        if not 0 <= index < len(names) or names[index] not in UNIFORM_CLASSES:
            continue
        box = pixel_box(image, centre_x, centre_y, width, height)
        area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
        current = best.get(names[index])
        if current is None or area > max(0, current.box[2] - current.box[0]) * (current.box[3] - current.box[1]):
            best[names[index]] = Detection(names[index], box, 0.9)
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, default=200,
                        help="how many labelled photos to replay (default 200)")
    parser.add_argument("--min-pass", type=float, default=85.0,
                        help="smallest share of a class the rules may reject (default 85)")
    args = parser.parse_args()

    if not DATASET.is_dir():
        print(f"Dataset not found: {DATASET}")
        return 1

    engine = FaceEngine()
    engine.load()
    if not engine.available:
        print(f"Face engine unavailable: {engine.error}")
        return 1

    names = index_to_name()
    kept: dict[str, int] = {name: 0 for name in UNIFORM_CLASSES}
    seen: dict[str, int] = {name: 0 for name in UNIFORM_CLASSES}
    frames = 0
    no_face = 0
    worst: list[tuple[str, str]] = []

    for split in SPLITS:
        images, labels = DATASET / split / "images", DATASET / split / "labels"
        if not labels.is_dir():
            continue
        for label_file in sorted(labels.glob("*.txt")):
            if frames >= args.images:
                break
            image_path = next((images / f"{label_file.stem}{suffix}" for suffix in BOXES
                               if (images / f"{label_file.stem}{suffix}").is_file()), None)
            if image_path is None:
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            ground_truth = labelled_detections(label_file, names, image)
            if not ground_truth:
                continue
            faces = engine.detect(image, embed=False)
            frames += 1
            if not faces:
                no_face += 1
                continue
            height, width = image.shape[:2]
            biggest = max(faces, key=lambda face: (face.box[2] - face.box[0]) * (face.box[3] - face.box[1]))
            candidates = {name: [detection] for name, detection in ground_truth.items()}
            worn, detached = associate_worn(candidates, width, height, tuple(biggest.box))

            for name, detection in ground_truth.items():
                seen[name] += 1
                if _status(name, worn) != "not_detected":
                    kept[name] += 1
                elif len(worst) < 12:
                    worst.append((name, f"{image_path.name}: face {biggest.box} vs {name} {detection.box}"))

    print(f"{frames} photo(s) replayed, {no_face} with no face the engine could anchor on\n")
    print(f"{'class':26s} {'labelled':>9s} {'worn':>6s} {'rate':>7s}")
    print("-" * 52)
    failed: list[str] = []
    for name in UNIFORM_CLASSES:
        if not seen[name]:
            print(f"{name:26s} {0:9d}      -       -")
            continue
        rate = 100 * kept[name] / seen[name]
        print(f"{name:26s} {seen[name]:9d} {kept[name]:6d} {rate:6.1f}%")
        if rate < args.min_pass:
            failed.append(name)

    if failed:
        print(f"\nFAIL: {', '.join(failed)} wear less than {args.min_pass:.0f}% of their own labels.")
        print("The geometry in app/uniform.py is too tight; it turns students into")
        print("violations, which is the same failure as counting a hanger as worn.")
        for name, detail in worst:
            print(f"  {name}: {detail}")
        return 1
    print("\nOK: real students keep their own clothing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

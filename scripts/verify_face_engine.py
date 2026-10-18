"""Measure the face engine on real images.

Answers three questions the code cannot decide by itself:
  1. Which YuNet landmark ordering lines up with the ArcFace template?
  2. Does the same face stay similar across crops/lighting changes?
  3. Do different faces stay far apart?

Run from the project root:
    .venv\\Scripts\\python.exe scripts\\verify_face_engine.py [images ...]
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config, face_engine  # noqa: E402

SIDE = 960  # detection working size used by the tests below
SAMPLES_DIR = "samples"
RAW_PHOTO_DIR = "datasets/raw_photos"


def default_images() -> list[Path]:
    """Fall back to the checked-in samples, then to the raw photos in the dataset."""
    root = Path(__file__).resolve().parent.parent
    for folder in (root / SAMPLES_DIR, root / RAW_PHOTO_DIR):
        found = sorted(folder.glob("*.jpg"))
        if found:
            return found[:8]
    return []


def load(path: Path) -> np.ndarray | None:
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    height, width = image.shape[:2]
    scale = min(1.0, SIDE / max(height, width))
    if scale < 1.0:
        image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return image


def variants(image: np.ndarray) -> list[np.ndarray]:
    """Mild copies of the same photo - a same-identity test set."""
    height, width = image.shape[:2]
    bright = cv2.convertScaleAbs(image, alpha=1.15, beta=8)
    soft = cv2.GaussianBlur(image, (3, 3), 0)
    angle = 6.0
    centre = (width / 2, height / 2)
    matrix = cv2.getRotationMatrix2D(centre, angle, 0.97)
    turned = cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    return [image, bright, soft, turned]


def mean_self_similarity(engine, permutation, image) -> float | None:
    face_engine.YUNET_TO_TEMPLATE = permutation
    vectors = []
    for item in variants(image):
        faces = engine.detect(item, embed=True)
        if faces and faces[0].embedding is not None:
            vectors.append(faces[0].embedding)
    if len(vectors) < 2:
        return None
    matrix = np.array(vectors, dtype=np.float32)
    similarity = matrix @ matrix.T
    return float(similarity[np.triu_indices(len(matrix), k=1)].mean())


def main() -> int:
    paths = [Path(arg) for arg in sys.argv[1:]] or default_images()
    paths = [path for path in paths if path.is_file()]
    if not paths:
        print("No sample images found; pass image paths as arguments.")
        return 1

    engine = face_engine.FaceEngine()
    engine.load()
    if not engine.available:
        print("Face engine unavailable:", engine.error)
        return 1

    print(f"Engine ready. Samples: {', '.join(p.name for p in paths)}\n")
    try:
        engine._detector.setScoreThreshold(0.5)  # tolerate harder test images
    except Exception:
        pass

    samples = []
    for path in paths:
        image = load(path)
        if image is None:
            continue
        started = time.perf_counter()
        face_engine.YUNET_TO_TEMPLATE = (0, 1, 2, 3, 4)
        faces = engine.detect(image, embed=False)
        elapsed = time.perf_counter() - started
        sizes = [f"{f.box[2] - f.box[0]}x{f.box[3] - f.box[1]}" for f in faces]
        print(f"{path.name:34s} {image.shape[1]}x{image.shape[0]} faces={len(faces)} "
              f"scores={[round(f.score, 2) for f in faces]} boxes={sizes} {elapsed * 1000:.0f}ms")
        if faces:
            samples.append((path, image, faces))

    usable = [(path, image, faces[0]) for path, image, faces in samples if faces]
    if not usable:
        print("\nNo faces detected in any sample.")
        return 1

    print("\nLandmark ordering test (mean self-similarity across same-photo variants):")
    results = {}
    for permutation in itertools.permutations(range(5)):
        if permutation[2] != 2:  # the nose landmark keeps its slot
            continue
        scores = [mean_self_similarity(engine, permutation, image) for _, image, _ in usable[:4]]
        scores = [score for score in scores if score is not None]
        if scores:
            results[permutation] = float(np.mean(scores))

    ranked = sorted(results.items(), key=lambda item: item[1], reverse=True)
    if not ranked:
        print("  every sample lost its face under augmentation - nothing to compare")
        return 1
    for permutation, score in ranked[:8]:
        print(f"  {permutation}  self-similarity {score:.3f}")
    best = ranked[0][0]
    print(f"\n=> YUNET_TO_TEMPLATE = {best}  (write this into app/face_engine.py)")

    face_engine.YUNET_TO_TEMPLATE = best
    print("\nCross-photo similarity (different frames of the same scene):")
    embeddings = []
    for path, image, _ in usable:
        faces = engine.detect(image, embed=True)
        if faces and faces[0].embedding is not None:
            embeddings.append((path.name, faces[0].embedding))
    if len(embeddings) >= 2:
        matrix = np.array([item[1] for item in embeddings])
        similarity = matrix @ matrix.T
        labels = [name for name, _ in embeddings]
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                value = float(similarity[i, j])
                verdict = "SAME PERSON" if value >= config.FACE_MATCH_THRESHOLD else "different"
                print(f"  {labels[i][-12:]} vs {labels[j][-12:]}: {value:.3f}  {verdict}")
    print("\nVerification complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

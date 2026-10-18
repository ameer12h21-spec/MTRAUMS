r"""Train a candidate YOLO uniform detector without touching the active model.

    .venv\Scripts\python.exe training\train_uniform.py --epochs 60 --imgsz 512
    .venv\Scripts\python.exe scripts\evaluate_uniform.py            # compare
    .venv\Scripts\python.exe scripts\evaluate_uniform.py --promote  # keep the winner

The dataset is small, so the default settings lean hard on augmentation
(mosaic, hue/scale/flip) which matters more than extra epochs here.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("ULTRALYTICS_SETTINGS_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=config.UNIFORM_DATASET_YAML)
    parser.add_argument("--base", type=Path, default=config.PRETRAINED_MODELS_DIR / "yolo11n.pt",
                        help="COCO backbone used to start training")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu", help="cpu, 0 for the first GPU, or auto")
    parser.add_argument("--patience", type=int, default=25, help="stop early after this many idle epochs")
    args = parser.parse_args()

    if not args.data.is_file():
        raise SystemExit(f"Dataset YAML not found: {args.data}\n"
                         "Extract the dataset zip and run scripts/prepare_dataset.py first.")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install ultralytics in this environment: pip install -r requirements.txt") from exc

    run_name = datetime.now().strftime("candidate_%Y%m%d_%H%M%S")
    model = YOLO(str(args.base))
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(ROOT / "training" / "runs" / "uniform"),
        name=run_name,
        patience=args.patience,
        # Augmentation: the cohort is one uniform on many backgrounds/lightings.
        hsv_h=0.018, hsv_s=0.7, hsv_v=0.5,
        degrees=6.0, translate=0.12, scale=0.45,
        shear=4.0, perspective=0.001,
        flipud=0.0, fliplr=0.5,
        mosaic=1.0, mixup=0.15, copy_paste=0.1,
        erasing=0.3,
        cache=True, workers=2, seed=7, deterministic=True,
    )

    best = ROOT / "training" / "runs" / "uniform" / run_name / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit(f"Training finished without best.pt: {best}")

    config.UNIFORM_CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    destination = config.UNIFORM_CANDIDATES_DIR / f"uniform_{run_name}.pt"
    shutil.copy2(best, destination)
    print(f"\nCandidate saved: {destination}")
    print(f"The active {config.UNIFORM_MODEL} was NOT changed.")
    print("Compare it:  .venv\\Scripts\\python.exe scripts\\evaluate_uniform.py --promote")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

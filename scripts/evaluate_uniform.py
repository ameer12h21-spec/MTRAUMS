r"""Evaluate uniform-detector checkpoints against the extracted dataset.

Compares candidate .pt files on the validation split, reports per-class and
overall mAP, and can promote the winner to models/uniform/uniform_best.pt.

    .venv\Scripts\python.exe scripts\evaluate_uniform.py                # compare
    .venv\Scripts\python.exe scripts\evaluate_uniform.py --promote      # keep best
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.uniform import UNIFORM_CLASSES  # noqa: E402

# The active weight plus every checkpoint kept in models/uniform/candidates and
# models/uniform/legacy.
DEFAULT_CANDIDATES = ([config.UNIFORM_MODEL]
                      + sorted(config.UNIFORM_CANDIDATES_DIR.glob("*.pt"))
                      + sorted(config.LEGACY_UNIFORM_MODELS_DIR.glob("*.pt")))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=config.UNIFORM_DATASET_YAML)
    parser.add_argument("--split", default="val")
    parser.add_argument("--imgsz", type=int, default=config.UNIFORM_IMG_SIZE)
    parser.add_argument("--conf", type=float, default=0.25, help="NMS conf for mAP scoring")
    parser.add_argument("--promote", action="store_true",
                        help=f"copy the best model to {config.UNIFORM_MODEL}")
    args = parser.parse_args()

    candidates = args.models if args.models else DEFAULT_CANDIDATES
    if not args.data.is_file():
        print(f"Dataset yaml not found: {args.data}\n"
              "Extract datasets/uniform_roboflow_export.zip into datasets/uniform first.")
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics is not installed in this environment.")
        return 1

    results = []
    for model_path in candidates:
        model_path = Path(model_path)
        if not model_path.is_file():
            continue
        print(f"\n=== {model_path.name} ===")
        try:
            model = YOLO(str(model_path))
            metrics = model.val(data=str(args.data), split=args.split, imgsz=args.imgsz,
                                conf=args.conf, verbose=False, plots=False)
        except Exception as exc:
            print(f"  failed: {exc}")
            continue
        per_class = {}
        names = model.names
        maps = getattr(metrics.box, "maps", None)
        if maps is not None:
            for index, map50 in enumerate(maps):
                per_class[str(names.get(index, index))] = round(float(map50), 3)
        summary = {
            "path": model_path,
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50-95": round(float(metrics.box.map), 4),
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
            "classes": per_class,
        }
        results.append(summary)
        print(f"  mAP50 {summary['mAP50']:.3f}  mAP50-95 {summary['mAP50-95']:.3f}  "
              f"P {summary['precision']:.3f}  R {summary['recall']:.3f}")
        for name in UNIFORM_CLASSES:
            print(f"    {name:26s} mAP50 {per_class.get(name, float('nan')):.3f}")

    if not results:
        print("No candidate model could be evaluated.")
        return 1

    results.sort(key=lambda item: item["mAP50"], reverse=True)
    best = results[0]
    print("\nRanking:")
    for item in results:
        print(f"  {item['mAP50']:.4f}  {item['path'].name}")
    print(f"\nBest: {best['path']}")

    if args.promote:
        active = config.UNIFORM_MODEL
        if active.resolve() != best["path"].resolve():
            # A promoted weight never overwrites silently: the one it replaces is
            # kept in models/uniform/legacy so the change can be rolled back.
            config.LEGACY_UNIFORM_MODELS_DIR.mkdir(parents=True, exist_ok=True)
            if active.is_file():
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup = config.LEGACY_UNIFORM_MODELS_DIR / f"uniform_replaced_{stamp}.pt"
                shutil.copy2(active, backup)
                print(f"Previous active model archived as {backup}")
            shutil.copy2(best["path"], active)
            print(f"Activated {active}")
        else:
            print("The best model is already active.")
    else:
        print("Re-run with --promote to make the best model active.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

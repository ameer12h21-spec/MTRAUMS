r"""Report exactly what is installed and what is still missing.

start.bat uses this instead of importing the packages: importing ultralytics pulls
in torch, which takes several seconds and hides the real answer behind a traceback.
``importlib`` reads the same facts from disk without executing anything, so the
report is instant even on an empty virtual environment.

    .venv\Scripts\python.exe scripts\check_setup.py
    .venv\Scripts\python.exe scripts\check_setup.py --deps      packages only
    .venv\Scripts\python.exe scripts\check_setup.py --json

Exit codes: 0 nothing missing, 1 something is missing.
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# import name -> distribution name, in the order they are worth installing
REQUIRED = (
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("multipart", "python-multipart"),
    ("pydantic", "pydantic"),
    ("dotenv", "python-dotenv"),
    ("cryptography", "cryptography"),
    ("numpy", "numpy"),
    ("PIL", "pillow"),
    ("cv2", "opencv-contrib-python"),
    ("onnxruntime", "onnxruntime"),
    ("torch", "torch"),
    ("ultralytics", "ultralytics"),
    ("pytest", "pytest"),
    ("httpx", "httpx"),
)


def packages() -> list[dict[str, str]]:
    rows = []
    for import_name, dist_name in REQUIRED:
        installed = None
        try:
            installed = metadata.version(dist_name)
        except metadata.PackageNotFoundError:
            pass
        # A distribution can be listed yet unimportable (half-installed after a
        # dropped download), so both answers are needed.
        importable = importlib.util.find_spec(import_name) is not None
        if installed and importable:
            state = "ok"
        elif installed:
            state = "broken"
        else:
            state = "missing"
        rows.append({"package": dist_name, "version": installed or "", "state": state})
    return rows


def weights() -> list[dict[str, object]]:
    from app import config  # config is standard-library safe

    entries = (
        (config.YUNET_MODEL, "YuNet face detector"),
        (config.ARCFACE_MODEL, "ArcFace recogniser"),
        (config.UNIFORM_MODEL, "uniform model (YOLO)"),
    )
    rows = []
    for path, label in entries:
        size = path.stat().st_size if path.is_file() else 0
        rows.append({"label": label, "path": str(path.relative_to(ROOT)), "bytes": size})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--deps", action="store_true", help="check packages only")
    parser.add_argument("--json", action="store_true", help="machine readable output")
    arguments = parser.parse_args()

    rows = packages()
    missing = [row for row in rows if row["state"] != "ok"]
    files = [] if arguments.deps else weights()
    absent = [item for item in files if not item["bytes"]]

    if arguments.json:
        print(json.dumps({"packages": rows, "models": files,
                          "missing_packages": [r["package"] for r in missing],
                          "missing_models": [f["label"] for f in absent]}, indent=2))
    else:
        print("Packages")
        for row in rows:
            print(f"  {row['state']:<7} {row['package']:<24} {row['version']}")
        if files:
            print("Model weights")
            for item in files:
                state = "ok" if item["bytes"] else "MISSING"
                size = f"{item['bytes'] / 2**20:.1f} MB" if item["bytes"] else "-"
                print(f"  {state:<7} {item['label']:<24} {item['path']}  {size}")

    if missing or absent:
        if not arguments.json:
            print()
            for row in missing:
                print(f"  need      {row['package']}")
            for item in absent:
                print(f"  need      {item['label']}  ({item['path']})")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

r"""Download the pretrained weights this project needs.

Idempotent: files that already exist with a plausible size are left alone.
Everything is written inside the project folder.

    .venv\Scripts\python.exe scripts\download_models.py
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
BUFFALO_SC_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
ARCFACE_MEMBER = "w600k_mbf.onnx"
YOLO_BACKBONE_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"

MINIMUM_SIZES = {
    config.YUNET_MODEL: 150_000,
    config.ARCFACE_MODEL: 5_000_000,
    config.PRETRAINED_MODELS_DIR / "yolo11n.pt": 1_000_000,
}


def fetch(url: str, destination: Path, label: str) -> bool:
    if destination.is_file() and destination.stat().st_size >= MINIMUM_SIZES.get(destination, 1000):
        print(f"  ok      {label} ({destination.name})")
        return True
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"  getting {label} -> {destination.relative_to(ROOT)}")
    request = urllib.request.Request(url, headers={"User-Agent": "attendance-system-setup"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            payload = response.read()
    except Exception as exc:
        print(f"  FAILED  {label}: {exc}")
        return False
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.write_bytes(payload)
    temporary.replace(destination)
    print(f"  saved   {label} ({len(payload) / 1e6:.1f} MB)")
    return True


def fetch_arcface() -> bool:
    destination = config.ARCFACE_MODEL
    if destination.is_file() and destination.stat().st_size >= MINIMUM_SIZES[destination]:
        print(f"  ok      ArcFace recognizer ({destination.name})")
        return True
    buffer = io.BytesIO()
    request = urllib.request.Request(BUFFALO_SC_URL, headers={"User-Agent": "attendance-system-setup"})
    print("  getting ArcFace recognizer from the InsightFace buffalo_sc pack")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            buffer.write(response.read())
        with zipfile.ZipFile(buffer) as archive:
            archive.extract(ARCFACE_MEMBER, destination.parent)
        # The zip ships the vendor's terse name; the project uses a descriptive one.
        (destination.parent / ARCFACE_MEMBER).replace(destination)
    except Exception as exc:
        print(f"  FAILED  ArcFace recognizer: {exc}")
        return False
    print(f"  saved   ArcFace recognizer ({destination.stat().st_size / 1e6:.1f} MB)")
    return True


def main() -> int:
    print("Downloading model weights into models/:")
    ok = True
    ok &= fetch(YUNET_URL, config.YUNET_MODEL, "YuNet face detector")
    ok &= fetch_arcface()
    # Only retraining reads the backbone, so a laptop with no internet can still run the
    # kiosk without it; failing here would stop a perfectly usable installation.
    if not fetch(YOLO_BACKBONE_URL, config.PRETRAINED_MODELS_DIR / "yolo11n.pt",
                 "YOLO11n backbone (training only)"):
        print("  note    the training backbone is missing - recognition and uniform "
              "checks do not need it.")
    if not config.UNIFORM_MODEL.is_file():
        print(f"  note    uniform model not found at {config.UNIFORM_MODEL.relative_to(ROOT)}; "
              "face attendance still works, uniform checks will report 'model unavailable'.")
    print("Done." if ok else "Some downloads failed - re-run with an internet connection.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

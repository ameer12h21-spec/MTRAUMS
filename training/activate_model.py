r"""Promote a validated YOLO checkpoint to the active uniform model, with rollback.

    .venv\Scripts\python.exe training\activate_model.py models\uniform\candidates\uniform_candidate_xxx.pt

Prefer scripts/evaluate_uniform.py --promote when you want the benchmark to pick
the winner; this script activates the exact file you name.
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path, help="Path to a validated .pt checkpoint")
    args = parser.parse_args()

    candidate = args.candidate if args.candidate.is_absolute() else ROOT / args.candidate
    if not candidate.is_file() or candidate.suffix.lower() != ".pt":
        raise SystemExit(f"Candidate must be an existing .pt file: {candidate}")

    active = config.UNIFORM_MODEL
    if active.resolve() == candidate.resolve():
        raise SystemExit("That file is already the active model.")

    # Keep the weight being replaced so a bad promotion can be rolled back.
    config.LEGACY_UNIFORM_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if active.is_file():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = config.LEGACY_UNIFORM_MODELS_DIR / f"uniform_replaced_{stamp}.pt"
        shutil.copy2(active, backup)
        print(f"Previous model archived as: {backup}")

    active.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(candidate, active)
    print(f"Activated: {active}")
    print("Restart the application and check /api/status and the Uniform compliance page.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

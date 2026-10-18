r"""Download every dependency into wheels/ so another laptop needs no internet.

Copy the finished wheels folder next to the project on the offline machine and
start.bat installs straight from it (``pip install --no-index --find-links wheels``).
pip picks wheels by the interpreter's version tag, so fetch with the same Python
minor version the target laptop has - or pass --python-version for that one.

    .venv\Scripts\python.exe scripts\fetch_wheels.py
    .venv\Scripts\python.exe scripts\fetch_wheels.py --python-version 3.12
    .venv\Scripts\python.exe scripts\fetch_wheels.py --list      # what is already there
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WHEELS = ROOT / "wheels"
REQUIREMENTS = ROOT / "requirements.txt"
MANIFEST = WHEELS / "FETCHED.txt"
ATTEMPTS = 3


def current() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def command(python_version: str | None) -> list[str]:
    cmd = [sys.executable, "-m", "pip", "download", "-r", str(REQUIREMENTS), "-d", str(WHEELS)]
    if python_version and python_version != current():
        # Cross-fetching only works with prebuilt wheels, which every dependency is.
        cmd += ["--platform", "win_amd64", "--python-version", python_version,
                "--only-binary", ":all:"]
    return cmd


def write_manifest(python_version: str | None) -> None:
    tag = python_version or current()
    MANIFEST.write_text(
        "These wheels install on Windows 10/11, 64-bit, Python " + tag + ".\n"
        "They were fetched by scripts/fetch_wheels.py on "
        + f"Python {current()} ({sys.version.split()[0]}).\n"
        "start.bat uses them automatically when the folder sits next to the project.\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--python-version", help="target interpreter, e.g. 3.12 "
                                                 f"(this one is {current()})")
    parser.add_argument("--list", action="store_true", help="count what is already in wheels/")
    arguments = parser.parse_args()

    if arguments.list:
        if not WHEELS.is_dir():
            print(f"{WHEELS.name}/ does not exist yet")
            return 1
        files = sorted(p for p in WHEELS.iterdir() if p.suffix in {".whl", ".tar.gz"})
        total = sum(p.stat().st_size for p in files) / 2**20
        print(f"{len(files)} archive(s), {total:.0f} MB in {WHEELS}")
        for path in files:
            print(f"  {path.name}")
        return 0

    if not REQUIREMENTS.is_file():
        print(f"requirements.txt is missing at {REQUIREMENTS}")
        return 1

    WHEELS.mkdir(exist_ok=True)
    cmd = command(arguments.python_version)
    print(f"Downloading every dependency into {WHEELS.name}/ "
          f"(about 350 MB, one time, for Python {arguments.python_version or current()})")
    for attempt in range(1, ATTEMPTS + 1):
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode == 0:
            write_manifest(arguments.python_version)
            files = [p for p in WHEELS.iterdir() if p.suffix in {".whl", ".tar.gz"}]
            total = sum(p.stat().st_size for p in files) / 2**20
            print(f"\nDone: {len(files)} archive(s), {total:.0f} MB in {WHEELS.name}/")
            print("Copy the whole project folder, wheels/ included, to the offline laptop.")
            return 0
        print(f"Attempt {attempt} of {ATTEMPTS} failed - retrying "
              "what is still missing (finished downloads are kept in the pip cache).")
    print("\nCould not fetch everything. Check the connection and run this script again; "
          "packages already in wheels/ are not downloaded twice.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

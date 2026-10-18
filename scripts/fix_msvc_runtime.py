r"""Put the Microsoft Visual C++ runtime where a compiled release can find it.

A plain Windows 11 laptop often has no Visual C++ redistributable installed. Everything in
this system then works except the uniform model, because `import torch` dies inside
c10.dll - which is what "Engine warm-up failed ... WinError 126" means. Windows searches
the folder holding the executable before it searches System32, so the three runtime DLLs
can simply live beside python.exe: no install, no administrator, no internet.

    :: inside a release folder, using the copy already in System32
    .\python\python.exe scripts\fix_msvc_runtime.pyc

    :: or from a folder of DLLs you carried over on a pen drive
    .\python\python.exe scripts\fix_msvc_runtime.pyc --from D:\vcruntime-fix
"""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import sys
from pathlib import Path

# The same three torch probes before it loads its own DLLs.
DLLS = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll")


def system_folder() -> Path:
    return Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"


def loadable(name: str) -> bool:
    """Can Windows load this DLL from where it stands right now?"""
    try:
        ctypes.CDLL(name)
        return True
    except OSError:
        return False


def missing() -> list[str]:
    return [name for name in DLLS if not loadable(name)]


def cpp_runtime() -> bool:
    return not missing()


def install(destination: Path, source: Path) -> tuple[list[str], list[str]]:
    """Copy the runtime DLLs into destination; return (copied, still-unavailable)."""
    destination.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for name in DLLS:
        origin = source / name
        if origin.is_file():
            target = destination / name
            if not target.is_file() or target.stat().st_size != origin.stat().st_size:
                shutil.copy2(origin, target)
            copied.append(name)
    if not copied:
        return [], missing()
    # A folder holding these DLLs only counts once Windows has been told about it.
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(destination))
    return copied, [name for name in DLLS if not loadable(name)]


def main() -> int:
    parser = argparse.ArgumentParser(description="carry the Microsoft C++ runtime into a release")
    parser.add_argument("--from", dest="source", help="folder holding the three DLLs")
    parser.add_argument("--into", dest="destination",
                        help="folder to drop them in (default: the one holding python.exe)")
    arguments = parser.parse_args()

    destination = Path(arguments.destination) if arguments.destination else Path(sys.executable).parent
    source = Path(arguments.source) if arguments.source else system_folder()
    if not source.is_dir():
        print(f"  source    {source} is not a folder.")
        print("            Copy vcruntime140.dll, vcruntime140_1.dll and msvcp140.dll into a")
        print("            folder from a working laptop and pass it with --from.")
        return 1

    before = missing()
    if not before:
        print("  ok        this machine already has the runtime; nothing to do")
        return 0
    print(f"  missing   {', '.join(before)}")

    copied, still = install(destination, source)
    if not copied:
        print(f"  FAILED    {source} holds none of {', '.join(DLLS)}")
        return 1
    print(f"  copied    {', '.join(copied)} into {destination}")
    if still:
        print(f"  FAILED    these still cannot load: {', '.join(still)}")
        print("            Install https://aka.ms/vs/17/release/vc_redist.x64.exe instead.")
        return 1
    print("  ok        the runtime loads; start.bat will get the uniform model now")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

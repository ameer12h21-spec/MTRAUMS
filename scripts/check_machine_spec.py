r"""Ask one question before anything is installed: can this laptop run the kiosk?

Everything here is standard library, so it works on a machine with an empty
virtual environment. The system does face detection, embedding matching and YOLO
uniform detection in one CPU process, which needs real RAM and cores; a tired
netbook will install fine and then crawl, so it is better told no up front than
left to time out mid-attendance.

    .venv\Scripts\python.exe scripts\check_machine_spec.py

Exit codes: 0 the machine qualifies (warnings may still be printed),
3 it does not qualify, 4 the check itself could not read this machine.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MIN_PYTHON = (3, 11)
MAX_PYTHON = (3, 14)
MIN_RAM_GB = 6.0
COMFORTABLE_RAM_GB = 8.0
MIN_CORES = 2
COMFORTABLE_CORES = 4
# The virtual environment alone is about 1.6 GB (torch is the heavy one), then
# model weights, downloads and evidence photos need room to breathe.
MIN_DISK_GB = 4.0
COMFORTABLE_DISK_GB = 8.0


def _gb(value: float) -> str:
    return f"{value:.1f} GB"


# The three DLLs torch probes before it loads c10.dll; without them the uniform engine fails.
CPP_RUNTIME = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll")


def cpp_runtime() -> bool:
    """Can Windows load the Microsoft C++ runtime that torch's own DLLs need?

    A compiled release carries its own copies next to python.exe, so this passes there even
    on a laptop that has never installed the redistributable.
    """
    if os.name != "nt":
        return True
    try:
        for name in CPP_RUNTIME:
            ctypes.CDLL(name)
    except OSError:
        return False
    return True


def memory() -> tuple[float, float] | None:
    """Installed and free physical memory, in GB."""
    if os.name == "nt":

        class Status(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = Status()
        status.dwLength = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return status.ullTotalPhys / 2**30, status.ullAvailPhys / 2**30
    try:  # Linux and WSL
        with open("/proc/meminfo", encoding="utf-8") as handle:
            values = {}
            for line in handle:
                parts = line.split()
                if len(parts) >= 2:
                    values[parts[0].rstrip(":")] = int(parts[1])
        total = values.get("MemTotal", 0) / 2**20
        free = values.get("MemAvailable", values.get("MemFree", 0)) / 2**20
        return (total, free) if total else None
    except OSError:
        return None


def operating_system() -> str:
    name = platform.system()
    if name == "Windows":
        release = platform.release()
        build = ""
        windows_version = getattr(sys, "getwindowsversion", lambda: None)()
        if windows_version is not None and int(release or 0) >= 10:
            build = f" build {windows_version.build}"
        return f"Windows {release}{build}"
    return f"{name} {platform.release()}".strip()


def bits() -> int:
    return struct.calcsize("P") * 8


def disk() -> float:
    try:
        return shutil.disk_usage(ROOT).free / 2**30
    except OSError:
        return float("inf")


def report() -> tuple[list[str], list[str], list[str]]:
    """What the machine looks like, what to warn about, and what rules it out."""
    shown: list[str] = []
    blockers: list[str] = []
    warnings: list[str] = []

    version = sys.version_info[:2]
    shown.append(f"python    {platform.python_version()} ({bits()}-bit, {os.name})")
    if bits() != 64:
        blockers.append("This is a 32-bit Python. The ONNX Runtime and PyTorch wheels this "
                        "system needs are 64-bit only.")
    if version < MIN_PYTHON:
        blockers.append(f"Python {version[0]}.{version[1]} is too old; 3.11 or newer is required.")
    elif version > MAX_PYTHON:
        warnings.append(f"Python {version[0]}.{version[1]} is newer than the 3.11-3.14 this "
                        "system is tested on; install into a 3.12 or 3.13 environment if the "
                        "dependency step cannot find packages.")

    os_name = operating_system()
    shown.append(f"os        {os_name}")
    if platform.system() != "Windows":
        warnings.append(f"{os_name} is not the tested platform (Windows 10 or 11). The kiosk "
                        "should still run, but the .bat launchers will not.")

    cores = os.cpu_count() or 1
    shown.append(f"cpu       {cores} logical core(s), {platform.machine()}")
    if cores < MIN_CORES:
        blockers.append("The kiosk needs at least 2 CPU cores to watch the camera and grade a "
                        "frame at the same time.")
    elif cores < COMFORTABLE_CORES:
        warnings.append(f"{cores} core(s): expect a frame to take around a second instead of "
                        "about a third of a second.")

    ram = memory()
    if ram is None:
        shown.append("ram       could not be read")
        warnings.append("Physical memory could not be read, so it was not checked.")
    else:
        total, free = ram
        shown.append(f"ram       {_gb(total)} installed, {_gb(free)} free")
        if total < MIN_RAM_GB:
            blockers.append(f"{_gb(total)} of RAM is not enough. The face engine, the uniform "
                            f"model and the web server run in one process and need at least "
                            f"{MIN_RAM_GB:.0f} GB.")
        elif total < COMFORTABLE_RAM_GB:
            warnings.append(f"{_gb(total)} RAM will run the kiosk, but close other programs first; "
                            f"{_gb(COMFORTABLE_RAM_GB)} or more is comfortable.")

    space = disk()
    shown.append(f"disk      {_gb(space)} free at {ROOT}")
    if space < MIN_DISK_GB:
        blockers.append(f"Only {_gb(space)} free where the project lives. The dependencies, model "
                        f"weights and evidence photos need at least {_gb(MIN_DISK_GB)}.")
    elif space < COMFORTABLE_DISK_GB:
        warnings.append(f"{_gb(space)} free is enough to install, but evidence photos accumulate "
                        "and need room later.")

    if not cpp_runtime():
        warnings.append("Windows has no Microsoft Visual C++ 2015-2022 runtime here, which is what "
                        "torch loads the uniform model through. Face attendance still works; the "
                        "uniform check reports 'model unavailable'. Install vc_redist.x64.exe from "
                        "https://aka.ms/vs/17/release/vc_redist.x64.exe, or copy the three runtime "
                        "DLLs from a working laptop into the python folder of a compiled release.")

    try:
        probe = ROOT / ".write-probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError:
        blockers.append("This project folder is read-only, so the system cannot store its "
                        "database or evidence. Copy the folder somewhere writable, e.g. your "
                        "Desktop, and run start.bat from there.")

    return shown, warnings, blockers


def main() -> int:
    try:
        shown, warnings, blockers = report()
    except Exception as exc:  # a broken driver can make even this fail
        print(f"  could not check  {exc}")
        return 4
    for line in shown:
        print(f"  {line}")
    for line in warnings:
        print(f"  caution   {line}")
    print()
    if blockers:
        print("  This machine does not meet the minimum requirements:")
        for reason in blockers:
            print(f"    - {reason}")
        print()
        print("  The kiosk will not run reliably here. Minimum is 64-bit Windows 10 or 11 with")
        print(f"  {MIN_CORES} cores, {MIN_RAM_GB:.0f} GB RAM and {MIN_DISK_GB:.0f} GB free space;")
        print(f"  {COMFORTABLE_CORES} cores, {COMFORTABLE_RAM_GB:.0f} GB RAM and "
              f"{COMFORTABLE_DISK_GB:.0f} GB free is comfortable.")
        return 3
    print("  verdict     this machine can run the kiosk")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

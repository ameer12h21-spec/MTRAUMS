r"""Build a folder you can hand to someone else: no readable source, and it stops
if anything in it is edited afterwards.

Every ``.py`` becomes a ``.pyc`` with no source beside it, every shipped module, page
and weight is recorded in ``MANIFEST.sha256``, and ``app/main.py`` re-reads that manifest
when the kiosk starts - so a build whose code or weights were changed refuses to run.

    .venv\Scripts\python.exe scripts\build_release.py
    .venv\Scripts\python.exe scripts\build_release.py --with-runtime --with-wheels
    .venv\Scripts\python.exe scripts\build_release.py --list

Plain build: the target laptop needs Python, the same minor version this was built
with, because bytecode is tied to it. ``--with-runtime`` carries a private copy of
Python and every dependency instead, so the folder runs on a laptop with nothing
installed - which is what you want for handing it to a classmate or an examiner.

Exit codes: 0 built, 1 refused (folder not empty, no --force), 2 the runtime build failed.
"""

from __future__ import annotations

import argparse
import importlib.util
import platform
import py_compile
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import config  # noqa: E402  - product name and version come from one place

DEFAULT_OUT = ROOT / "release" / f"{config.PRODUCT_SHORT}-{config.RELEASE_VERSION}"
WHEELS = ROOT / "wheels"
RUNTIME = "python"

# Compiled to bytecode; nothing else from these folders ships.
COMPILE = ("app", "scripts")
SCRIPTS = ("check_machine_spec.py", "check_setup.py", "download_models.py", "fetch_wheels.py",
           "smoke_test.py", "fix_msvc_runtime.py", "check_email_setup.py")
# Copied byte for byte.
FOLDERS = ("static", "samples")
WEIGHTS = ("models/face", "models/uniform/uniform_best.pt", "models/pretrained/yolo11n.pt")
# Read by the operator, not guarded by the manifest: they are allowed to edit these.
TEXT = ("requirements.txt", ".env.example", "README.md", "TROUBLESHOOTING.md", "RELEASE.txt",
        "start.bat")
# What the integrity check covers, by top-level folder.
GUARDED = ("app", "scripts", "static", "models", "samples")

EMBED_URL = "https://www.python.org/ftp/python/{version}/python-{version}-embed-amd64.zip"

DOC_HEADER = """\
> **This folder is a compiled release, not the source project.** The two documents you are
> reading describe the source tree, so read their commands with that in mind: where they say
> `.venv\\Scripts\\python.exe`, this folder uses `python\\python.exe`, and where they say
> `scripts\\<name>.py`, it holds the compiled `scripts\\<name>.pyc`. `RELEASE.txt` says what
> this build is, and `start.bat` here is the release launcher, not the installer. Its
> `[FAIL 7nn]` codes are listed under *Symptom: the compiled release will not start*.

"""


def python_tag() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def import_module(name: str):
    """Load a script sitting next to this one; the scripts folder is not a package."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def annotate_documents(destination: Path) -> None:
    """Put that warning in front of the copied documentation, above the title."""
    for name in ("README.md", "TROUBLESHOOTING.md"):
        path = destination / name
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            if not text.startswith(DOC_HEADER):
                path.write_text(DOC_HEADER + text, encoding="utf-8")


def compile_package(destination: Path) -> int:
    """One .pyc per module, no .py beside it, so nothing here reads as source."""
    count = 0
    for folder in COMPILE:
        keep = SCRIPTS if folder == "scripts" else None
        for source in sorted((ROOT / folder).glob("*.py")):
            if keep is not None and source.name not in keep:
                continue
            relative = Path(folder) / f"{source.stem}.pyc"
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            # dfile is what a traceback will show, so the build machine's paths stay on it.
            py_compile.compile(str(source), cfile=str(target), dfile=relative.as_posix(),
                               doraise=True)
            count += 1
    return count


def copy_rest(destination: Path) -> int:
    count = 0
    for folder in FOLDERS:
        source = ROOT / folder
        if not source.is_dir():
            continue
        for path in sorted(item for item in source.rglob("*") if item.is_file()):
            if "__pycache__" in path.parts:
                continue
            target = destination / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            count += 1
    for entry in WEIGHTS:
        source = ROOT / entry
        if source.is_dir():
            for path in sorted(item for item in source.iterdir() if item.is_file()):
                target = destination / entry / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
                count += 1
        elif source.is_file():
            target = destination / entry
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            count += 1
        else:
            print(f"  warning   {entry} is missing; that engine will report unavailable")
    for name in TEXT:
        source = ROOT / name
        if source.is_file() and name != "start.bat":
            shutil.copy2(source, destination / name)
            count += 1
    return count


def data_folder(destination: Path, keep_data: bool) -> None:
    from app import config

    folders = (config.DATA_DIR, config.DATABASES_DIR, config.EVIDENCE_DIR, config.KEYS_DIR,
               config.BACKUPS_DIR, config.ARCHIVES_DIR, config.DATA_DIR / "logs")
    if keep_data and (ROOT / "data").is_dir():
        for path in sorted(item for item in (ROOT / "data").rglob("*") if item.is_file()):
            target = destination / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        print("  carrying    your data folder - records, keys and photos travel with it")
        return
    for folder in folders:
        (destination / folder.relative_to(ROOT)).mkdir(parents=True, exist_ok=True)
    (destination / "data" / "README.txt").write_text(
        "This folder is what the kiosk writes: databases, backups and the encryption key.\n"
        "Every record - students, faces, attendance, uniform verdicts, e-mail settings and\n"
        "the annotated photos - is inside the .db file, encrypted with the key beside it.\n"
        "It starts empty, so the first run creates its own administrator account and\n"
        "password in data\\databases\\initial-admin-password.txt.\n",
        encoding="utf-8")
    print("  fresh data  empty databases and keys, so the recipient starts clean")


def bundle_wheels(destination: Path) -> int:
    if not WHEELS.is_dir() or not list(WHEELS.glob("*.whl")):
        print(f"  warning     no {WHEELS.name}/ folder - run scripts\\fetch_wheels.py first")
        return 0
    target = destination / WHEELS.name
    target.mkdir(parents=True, exist_ok=True)
    files = [path for path in sorted(WHEELS.iterdir()) if path.is_file()]
    for path in files:
        shutil.copy2(path, target / path.name)
    print(f"  bundled     {WHEELS.name}/ ({len(files)} archives)")
    return len(files)


def download(url: str, destination: Path) -> None:
    print(f"  getting     {url.rsplit('/', 1)[-1]}")
    request = urllib.request.Request(url, headers={"User-Agent": "attendance-release-build"})
    with urllib.request.urlopen(request, timeout=600) as response:
        destination.write_bytes(response.read())


def unpack_runtime(destination: Path, embed_zip: str | None) -> Path | None:
    """Drop a private, self-contained Python next to the app.

    The downloaded zip stays beside it, so rebuilding a release needs no internet.
    """
    version = platform.python_version()
    runtime = destination / RUNTIME
    archive = Path(embed_zip) if embed_zip else destination.parent / f"python-{version}-embed-amd64.zip"
    try:
        if not archive.is_file():
            download(EMBED_URL.format(version=version), archive)
        runtime.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(runtime)
    except Exception as exc:
        print(f"  FAILED      embedded Python ({type(exc).__name__}: {exc})")
        print(f"              url     {EMBED_URL.format(version=version)}")
        print("              or download that zip yourself and pass --embed-zip path\\to.zip")
        return None
    # An embedded build only looks where its ._pth file says, so both the project
    # folder (..) and site-packages (Lib\site-packages) have to be named there.
    for path in runtime.glob("python*._pth"):
        zip_name = next((item.name for item in runtime.glob("python*.zip")), "python3xx.zip")
        path.write_text("\n".join([zip_name, ".", "..", str(Path("Lib") / "site-packages"),
                                   "import site", ""]),
                        encoding="utf-8")
    (runtime / "Lib" / "site-packages").mkdir(parents=True, exist_ok=True)
    return runtime


def carry_msvc_runtime(runtime: Path) -> int:
    """Put the Microsoft C++ runtime beside the bundled python.exe.

    torch loads c10.dll on top of those DLLs, and a clean Windows 11 laptop has often never
    had the redistributable installed, which leaves the uniform engine dead there.
    """
    sibling = import_module("fix_msvc_runtime")
    origin = sibling.system_folder()
    torch_lib = runtime / "Lib" / "site-packages" / "torch" / "lib"
    folders = [runtime] + ([torch_lib] if torch_lib.is_dir() else [])
    carried = 0
    for name in sibling.DLLS:
        if not (origin / name).is_file():
            continue
        for folder in folders:
            shutil.copy2(origin / name, folder / name)
        carried += 1
    return carried


def install_into(runtime: Path) -> bool:
    """Fill the embedded Python with this project's dependencies."""
    target = runtime / "Lib" / "site-packages"
    cmd = [sys.executable, "-m", "pip", "install", "--target", str(target), "--upgrade",
           "--no-warn-script-location", "-r", str(ROOT / "requirements.txt")]
    if WHEELS.is_dir() and list(WHEELS.glob("*.whl")):
        cmd += ["--no-index", "--find-links", str(WHEELS)]
        print(f"  installing   from {WHEELS.name}/, no download")
    else:
        print("  installing   from PyPI")
    if subprocess.run(cmd, cwd=ROOT).returncode != 0:
        return False
    probe = subprocess.run([str(runtime / "python.exe"), "-c",
                            "import fastapi, uvicorn, cv2, onnxruntime, numpy, ultralytics;"
                            "import sys; print('  engines     load ok on', sys.version.split()[0])"],
                           cwd=ROOT)
    return probe.returncode == 0


def write_launcher(destination: Path, runtime: bool) -> None:
    values = {"@PYTAG@": python_tag(), "@MAJOR@": str(sys.version_info.major),
              "@MINOR@": str(sys.version_info.minor),
              "@BRAND@": f"{config.PRODUCT_SHORT} {config.RELEASE_VERSION}",
              "@BUNDLED@": "1" if runtime else "0"}
    text = LAUNCHER
    for key, value in values.items():
        text = text.replace(key, value)
    (destination / "start.bat").write_text(text, encoding="utf-8")


def write_note(destination: Path, runtime: bool, carried: int = 0) -> None:
    if carried:
        cpp = (f"carried ({carried} DLLs in the {RUNTIME} folder, so a laptop that never had "
               "the Visual C++ redistributable still loads the uniform model)")
    elif runtime:
        cpp = ("not carried - if the uniform model says WinError 126, run "
               "scripts\\fix_msvc_runtime.pyc or install vc_redist.x64.exe")
    else:
        cpp = ("not carried - this build installs on the target laptop, where start.bat checks "
               "the runtime and copies it in if Windows has it")
    (destination / "RELEASE.txt").write_text(
        f"{config.PRODUCT_NAME} ({config.PRODUCT_SHORT}) - release {config.RELEASE_VERSION}\n"
        f"built        {datetime.now():%Y-%m-%d %H:%M}\n"
        f"python       {python_tag()}\n"
        f"runtime      {'carried in the python folder' if runtime else 'not carried: install Python ' + python_tag()}\n"
        f"c++ runtime  {cpp}\n"
        "\n"
        "Start it with start.bat. There is no source code here: every module is compiled\n"
        f"bytecode for Python {python_tag()}, and MANIFEST.sha256 lists what was shipped, so\n"
        "the kiosk stops if code, pages or model weights are changed, replaced or removed.\n"
        "Records still belong to the operator: data\\ holds the database - students, faces,\n"
        "attendance, uniform verdicts, e-mail settings and the annotated photos, all\n"
        "encrypted inside one .db file - plus the key that unlocks it, and it stays out of\n"
        "that list, along with .env if you use one.\n",
        encoding="utf-8")


def write_manifest(destination: Path) -> tuple[Path, int, float]:
    from app import integrity

    guarded = [path for path in sorted(destination.rglob("*"))
               if path.is_file()
               and path.relative_to(destination).parts[0] in GUARDED]
    manifest = integrity.write(destination, guarded, root=destination)
    return manifest, len(guarded), sum(path.stat().st_size for path in guarded) / 2**20


def build(destination: Path, *, runtime: bool, wheels: bool, keep_data: bool,
          embed_zip: str | None) -> int:
    print(f"Building a release into {destination}\n")
    destination.mkdir(parents=True, exist_ok=True)
    compiled = compile_package(destination)
    copied = copy_rest(destination)
    if wheels:
        if runtime:
            print(f"  skipped     {WHEELS.name}/ - the {RUNTIME}\\ folder already carries every package")
        else:
            bundle_wheels(destination)
    embedded = None
    carried = 0
    if runtime:
        embedded = unpack_runtime(destination, embed_zip)
        if embedded is None or not install_into(embedded):
            print("\nThe embedded Python could not be filled with the dependencies.")
            print("Fix that, or build again without --with-runtime.")
            return 2
        carried = carry_msvc_runtime(embedded)
        if carried:
            print(f"  c runtime   {carried} DLLs copied into {RUNTIME}\\, so a laptop with no "
                  "Visual C++ install still loads the uniform model")
        else:
            print(f"  warning     this machine has no Microsoft C++ runtime to carry; a laptop "
                  f"without one will need scripts\\fix_msvc_runtime.pyc --from a folder of DLLs")
    data_folder(destination, keep_data)
    write_note(destination, runtime, carried)
    write_launcher(destination, runtime)
    annotate_documents(destination)
    manifest, guarded, size = write_manifest(destination)
    total = sum(path.stat().st_size for path in destination.rglob("*") if path.is_file()) / 2**20
    print(f"\n  compiled    {compiled} modules to bytecode, {copied} files copied")
    print(f"  guarded     {guarded} files ({size:.0f} MB) in {manifest.name}")
    print(f"  folder      {total:.0f} MB in total")
    print(f"  python      {python_tag()} - bytecode only runs on that version")
    print(f"  run it      {destination / 'start.bat'}")
    return 0


def listing() -> int:
    print("What a release build ships:")
    print("  app\\*.py and scripts\\*.py   compiled, no source left")
    print("    scripts: " + ", ".join(SCRIPTS))
    for folder in FOLDERS:
        print(f"  {folder}\\                    as it is")
    for entry in WEIGHTS:
        print(f"  {entry}")
    print("  " + ", ".join(name for name in TEXT if name not in {"start.bat", "RELEASE.txt"}))
    print("  data\\                       empty, unless --keep-data")
    print(f"  {WHEELS.name}\\                  only with --with-wheels")
    print(f"  {RUNTIME}\\                    only with --with-runtime (Python + dependencies)")
    print("  start.bat                   the release launcher")
    print("  RELEASE.txt, MANIFEST.sha256")
    print("\nEverything else - tests, datasets, training, this venv - stays in the source tree.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="build a no-source release folder")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="where to build")
    parser.add_argument("--force", action="store_true", help="replace a folder that has files in it")
    parser.add_argument("--with-runtime", action="store_true",
                        help="bundle a private Python so the target laptop needs nothing installed")
    parser.add_argument("--with-wheels", action="store_true",
                        help="copy the wheels folder in, so a plain build installs offline")
    parser.add_argument("--keep-data", action="store_true",
                        help="carry this machine's data folder instead of an empty one")
    parser.add_argument("--embed-zip", help="use a python-embed-amd64.zip already downloaded")
    parser.add_argument("--list", action="store_true", help="show what would be shipped")
    arguments = parser.parse_args()

    if arguments.list:
        return listing()
    destination = Path(arguments.out).resolve()
    if destination.resolve() == (ROOT / ".venv").resolve():
        print("Pick a different output folder.")
        return 1
    if destination.exists() and any(destination.iterdir()):
        if not arguments.force:
            print(f"{destination} already has files in it.")
            print("Add --force to replace it, or choose another folder with --out.")
            return 1
        shutil.rmtree(destination)
    return build(destination, runtime=arguments.with_runtime, wheels=arguments.with_wheels,
                 keep_data=arguments.keep_data, embed_zip=arguments.embed_zip)


LAUNCHER = r"""@echo off
setlocal EnableExtensions EnableDelayedExpansion
title @BRAND@ Compiled Release
cd /d "%~dp0"

rem ---------------------------------------------------------------------------
rem Compiled-release launcher. This build was made for Python @PYTAG@ - bytecode
rem only runs on the version it was compiled with - and it either carries its own
rem interpreter (@BUNDLED@=1, the python folder) or installs one on this laptop.
rem
rem The order is deliberate: the machine is asked whether it can run the kiosk
rem before anything is downloaded, and the server only starts once every package
rem imports, the weights are present and the manifest still matches.
rem
rem   start.bat                  run the kiosk
rem   CHECK_ONLY=1 start.bat     check this folder and the machine, then stop
rem   set PORT=8080 && start.bat listen somewhere else
rem   set MAX_TRIES=4            attempts before it takes a longer break
rem   set MAX_ROUNDS=2           rounds before it gives up (0 keeps going)
rem ---------------------------------------------------------------------------

if not defined PORT set "PORT=8000"
rem "set CHECK_ONLY=1 && start.bat" keeps the space before the && inside the value, so
rem take spaces out before comparing - otherwise the switch looks like it was never set.
if defined CHECK_ONLY set "CHECK_ONLY=%CHECK_ONLY: =%"
if defined MAX_TRIES set "MAX_TRIES=%MAX_TRIES: =%"
if defined MAX_ROUNDS set "MAX_ROUNDS=%MAX_ROUNDS: =%"
if not defined MAX_TRIES set "MAX_TRIES=3"
if not defined MAX_ROUNDS set "MAX_ROUNDS=0"
set "TRIES=0"
set "ROUNDS=0"
set "BROKEN=0"
if not exist "data\logs" mkdir "data\logs" 2>nul
set "LOGFILE=data\logs\setup.log"
set "URL=http://127.0.0.1:%PORT%"
set "PY="

echo(
echo   ==========================================================
echo    @BRAND@  -  ATTENDANCE AND UNIFORM MANAGEMENT SYSTEM
echo    compiled build  ^|  no source code  ^|  checks itself on every start
echo   ==========================================================
echo(

if exist "%~dp0python\python.exe" set "PY=%~dp0python\python.exe"
if not defined PY if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if defined PY goto :interpreter

if "@BUNDLED@"=="1" (
    echo   [FAIL 701] This folder is missing its python subfolder.
    echo            Copy the release again, whole - the interpreter lives in it.
    goto :pause_exit
)

echo   [1/5] Python @PYTAG@
set "BASE_PY="
call :try_python "py -3.@PYTAG@"
if not defined BASE_PY call :try_python python
if defined BASE_PY goto :make_venv
echo(
echo   [FAIL 702] Python @PYTAG@ was not found on this laptop.
echo            Compiled code only runs on the Python it was built with, so this
echo            build needs exactly @PYTAG@: https://www.python.org/downloads/
echo            Tick "Add python.exe to PATH" while installing, then run start.bat again.
goto :pause_exit

:make_venv
echo         Found !BASE_PY! - creating .venv with it.
!BASE_PY! -m venv .venv
if errorlevel 1 (
    echo   [FAIL 703] Could not create the .venv folder. It must be writable.
    goto :pause_exit
)
set "PY=.venv\Scripts\python.exe"
goto :machine

:interpreter
for /f "tokens=2 delims= " %%V in ('"%PY%" -V 2^>^&1') do echo   [1/5] Python %%V
"%PY%" -c "import sys; sys.exit(0 if sys.version_info[:2]==(@MAJOR@,@MINOR@) else 1)" >nul 2>nul
if not errorlevel 1 goto :machine
echo(
echo   [FAIL 706] This build was compiled for Python @PYTAG@; %PY% is a different one.
if exist "%~dp0.venv\Scripts\python.exe" (
    echo            Delete the .venv folder in this release and run start.bat again.
)
goto :pause_exit

rem ------------------------------------------------------- 2 / 5  the machine
rem     Asked before anything is downloaded: a laptop that cannot run the kiosk
rem     should not spend twenty minutes fetching 700 MB to find that out.
:machine
echo(
echo   [2/5] Can this laptop run it
rem     The uniform model loads through the Microsoft C++ runtime. A release built with
rem     --with-runtime carries those DLLs here already; this puts them back if something
rem     removed them, and says what to do if this laptop has never had them.
"%PY%" scripts\fix_msvc_runtime.pyc
"%PY%" scripts\check_machine_spec.pyc
if errorlevel 4 goto :deps
if errorlevel 3 goto :too_slow

rem ------------------------------------------------------- 3 / 5  dependencies
:deps
echo(
echo   [3/5] Dependencies
"%PY%" scripts\check_setup.pyc --deps --json >nul 2>nul
if not errorlevel 1 (
    echo         Every package this build needs is installed and importable.
    goto :weights
)
if "@BUNDLED@"=="1" goto :damaged_bundle
echo         Something is missing, so it is installed now. Leave this window open:
echo         a dropped attempt is repeated by itself, and packages already fetched
echo         stay in the pip cache, so progress is never thrown away.
if exist "wheels\*.whl" (
    set "OFFLINE_FIRST=1"
    echo         Found wheels\ - trying that first, it needs no internet.
)
if not defined OFFLINE_FIRST echo         No wheels folder here, so this needs an internet connection.
echo(

rem ------------------------------------------------------- install, retry, verify
:install
set /a TRIES+=1
if not "%OFFLINE_FIRST%"=="1" goto :install_online
echo         Attempt !TRIES! of %MAX_TRIES% - offline, from wheels\
"%PY%" -m pip install --no-index --find-links wheels --log "%LOGFILE%" -r requirements.txt
"%PY%" scripts\check_setup.pyc --deps --json >nul 2>nul
if not errorlevel 1 goto :deps_ready
echo         Those wheels did not finish the job - they were probably built for a
echo         different Python version, so the next attempt uses the internet.
set "OFFLINE_FIRST=0"

:install_online
echo         Attempt !TRIES! of %MAX_TRIES% - downloading from PyPI
"%PY%" -m pip install --retries 10 --timeout 180 --log "%LOGFILE%" -r requirements.txt
set "PIP_RC=%ERRORLEVEL%"
"%PY%" scripts\check_setup.pyc --deps --json >nul 2>nul
if not errorlevel 1 goto :deps_ready
if "%PIP_RC%"=="0" set /a BROKEN+=1
if !BROKEN! GEQ 2 goto :broken_install
echo(
echo         That attempt did not finish.
if !TRIES! LSS %MAX_TRIES% goto :short_break
goto :long_break

:short_break
set /a "WAIT=8*TRIES"
if %WAIT% GTR 60 set "WAIT=60"
echo         Going again in %WAIT% seconds - restarting this is not needed.
"%PY%" -c "import time;time.sleep(%WAIT%)"
goto :install

:long_break
set /a ROUNDS+=1
echo(
if not "%MAX_ROUNDS%"=="0" if !ROUNDS! GEQ %MAX_ROUNDS% goto :no_internet
echo         Round !ROUNDS! - it keeps going on its own, so there is nothing to rerun.
echo         Press Ctrl+C only if you would rather stop.
set /a "WAIT=20*ROUNDS"
if %WAIT% GTR 120 set "WAIT=120"
"%PY%" -c "import time;time.sleep(%WAIT%)"
set "TRIES=0"
goto :install

:deps_ready
echo         Every package this build needs is installed and importable.

rem ------------------------------------------------------- 4 / 5  weights, seal
:weights
echo(
echo   [4/5] Model weights and release seal
"%PY%" scripts\download_models.pyc
if errorlevel 1 (
    echo   [FAIL 707] Model weights are missing and could not be downloaded.
    echo            Copy the models folder from a working installation.
    goto :pause_exit
)

echo(
echo         Release manifest
"%PY%" -c "import sys;from pathlib import Path;from app import integrity;problems=integrity.verify(Path('.'));[print('            - '+x) for x in problems[:12]];sys.exit(70 if problems else 0)"
if not errorlevel 1 goto :sealed
echo(
echo   [FAIL 708] This build was modified after it shipped - the files are listed above.
echo            Restore the folder from the original copy of the release. That check
echo            lives inside the compiled application and cannot be switched off.
goto :pause_exit

:sealed
echo         unmodified

if "%CHECK_ONLY%"=="1" goto :check_only

rem ---------------------------------------------------------------- 5 / 5  kiosk
echo(
echo   [5/5] Kiosk
netstat -ano | findstr /r /c:":%PORT% .*LISTENING" >nul 2>nul
if not errorlevel 1 (
    echo         Port %PORT% is already in use. Close the other copy, or:
    echo             set PORT=8080 ^&^& start.bat
    goto :pause_exit
)
if exist "data\databases\initial-admin-password.txt" (
    echo         Administrator sign-in details: data\databases\initial-admin-password.txt
    echo(
)
echo         %URL%   (keep this window open - closing it stops the kiosk)
echo(
start "" /b "%PY%" -c "import time,webbrowser;time.sleep(3);webbrowser.open('%URL%')"
"%PY%" -m uvicorn app.main:app --host 127.0.0.1 --port %PORT%
if not errorlevel 1 goto :finish
set "RC=%ERRORLEVEL%"
echo(
if "%RC%"=="70" (
    echo   [FAIL 708] This build was modified after it shipped - the list is above.
    echo            Restore the folder from the original copy; that check cannot be
    echo            switched off, it is inside the compiled application.
) else (
    echo   [FAIL 709] The kiosk stopped by itself with exit code %RC%.
    echo            Read the lines above and %LOGFILE%.
)
goto :pause_exit

:check_only
echo(
echo   ==========================================================
echo    THIS FOLDER IS COMPLETE - CHECK_ONLY=1, nothing was started.
echo   ==========================================================
goto :pause_exit

:too_slow
echo(
echo   [FAIL 710] This laptop is below the minimum specification for the kiosk.
echo            README.md, "Which machines this runs on", has the table.
goto :pause_exit

:damaged_bundle
echo   [FAIL 704] The python folder in this release is incomplete: packages are missing
echo            from python\Lib\site-packages, and that interpreter carries no pip of
echo            its own, so this launcher cannot refill it.
echo            Copy the whole release folder again from the original build.
goto :pause_exit

:no_internet
echo(
echo   [FAIL 705] The dependencies were not installed in %MAX_ROUNDS% rounds.
echo            - connect a line that works and run start.bat again, or
echo            - have the release built with --with-runtime so the folder carries
echo              every package and needs no download at all, or
echo            - let it keep trying on its own:  set MAX_ROUNDS=0 ^&^& start.bat
echo            Detail: %LOGFILE%
goto :pause_exit

:broken_install
echo(
echo   [FAIL 711] pip reported a finished install twice, but these packages still
echo            cannot be imported:
"%PY%" scripts\check_setup.pyc --deps
echo(
echo            That is a broken install, not a slow connection. Pause the antivirus,
echo            delete the .venv folder in this release and run start.bat again -
echo            records, weights and wheels are not inside it. Detail: %LOGFILE%
goto :pause_exit

:pause_exit
echo(
pause
goto :finish

:try_python
%~1 -c "import sys; sys.exit(0 if sys.version_info[:2]==(@MAJOR@,@MINOR@) else 1)" >nul 2>nul
if errorlevel 1 exit /b 0
if defined BASE_PY exit /b 0
set "BASE_PY=%~1"
exit /b 0

:finish
endlocal
"""

if __name__ == "__main__":
    raise SystemExit(main())

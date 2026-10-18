"""Tests for the setup and release tools in scripts/.

They are the parts an operator meets on a laptop that has nothing installed yet, so
they are loaded by path (the scripts folder is not a package) and run against the
real interpreter. Nothing here starts a server or touches a database.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load(script: str):
    spec = importlib.util.spec_from_file_location(script, ROOT / "scripts" / f"{script}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def machine():
    return load("check_machine_spec")


@pytest.fixture(scope="module")
def setup():
    return load("check_setup")


@pytest.fixture(scope="module")
def wheels():
    return load("fetch_wheels")


@pytest.fixture(scope="module")
def runtime_fix():
    return load("fix_msvc_runtime")


# --------------------------------------------------------------- machine check

def test_every_line_the_report_prints_is_measured(machine, capsys):
    verdict = machine.main()
    shown = capsys.readouterr().out
    assert verdict in (0, 3)  # this machine decides which, not the test
    for label in ("python", "os", "cpu", "ram", "disk"):
        assert f"  {label}" in shown


def test_a_laptop_with_too_little_memory_is_refused_in_plain_words(machine, monkeypatch, capsys):
    monkeypatch.setattr(machine, "MIN_RAM_GB", 9_000.0)
    assert machine.main() == 3
    text = capsys.readouterr().out
    assert "does not meet the minimum requirements" in text
    assert "RAM" in text


def test_too_little_free_space_blocks_the_install(machine, monkeypatch):
    monkeypatch.setattr(machine, "MIN_DISK_GB", 9_000.0)
    _, _, blockers = machine.report()
    assert any("free" in reason.lower() for reason in blockers)


def test_a_project_folder_that_cannot_be_written_is_a_blocker(machine, tmp_path, monkeypatch):
    monkeypatch.setattr(machine, "ROOT", tmp_path / "not-here")
    _, _, blockers = machine.report()
    assert any("read-only" in reason for reason in blockers)


def test_a_32_bit_python_stops_the_build_before_it_starts(machine, monkeypatch):
    monkeypatch.setattr(machine, "bits", lambda: 32)
    _, _, blockers = machine.report()
    assert any("32-bit" in reason for reason in blockers)


def test_a_python_older_than_the_system_is_refused(machine, monkeypatch):
    monkeypatch.setattr(machine, "MIN_PYTHON", (99, 0))
    _, _, blockers = machine.report()
    assert any("too old" in reason for reason in blockers)


def test_a_python_newer_than_the_system_is_only_a_warning(machine, monkeypatch):
    monkeypatch.setattr(machine, "MAX_PYTHON", (3, 0))
    _, warnings, _ = machine.report()
    assert any("newer than" in reason for reason in warnings)


def test_a_laptop_without_the_c_runtime_is_told_how_to_fix_it(machine, monkeypatch):
    """A missing Visual C++ runtime kills only the uniform model, so it must not stop the kiosk."""
    monkeypatch.setattr(machine, "cpp_runtime", lambda: False)
    _, warnings, blockers = machine.report()
    reason = " ".join(warnings)
    assert "Visual C++" in reason
    assert "vc_redist.x64.exe" in reason
    assert "uniform" in reason
    assert not any("Visual C++" in reason for reason in blockers)


def test_a_machine_that_has_the_runtime_is_not_nagged_about_it(machine, monkeypatch):
    monkeypatch.setattr(machine, "cpp_runtime", lambda: True)
    _, warnings, _ = machine.report()
    assert not any("Visual C++" in reason for reason in warnings)


# ------------------------------------------------------------- c++ runtime repair

def test_the_repair_carries_every_dll_torch_loads(runtime_fix, tmp_path, monkeypatch):
    """Windows searches the folder holding python.exe, so copies there are enough.

    That is what lets a release run on a laptop that never had the redistributable -
    no install, no administrator, no internet.
    """
    source = tmp_path / "System32"
    source.mkdir()
    for name in runtime_fix.DLLS:
        (source / name).write_bytes(b"MZ")
    destination = tmp_path / "release" / "python"
    monkeypatch.setattr(runtime_fix, "loadable",
                        lambda name: (destination / name).is_file())

    copied, still = runtime_fix.install(destination, source)
    assert sorted(copied) == sorted(runtime_fix.DLLS)
    assert still == []
    assert all((destination / name).is_file() for name in runtime_fix.DLLS)


def test_a_folder_without_the_dlls_cannot_fix_anything(runtime_fix, tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    destination = tmp_path / "release" / "python"
    monkeypatch.setattr(runtime_fix, "loadable", lambda name: False)

    copied, still = runtime_fix.install(destination, empty)
    assert copied == []
    assert sorted(still) == sorted(runtime_fix.DLLS)


def test_the_repair_updates_a_dll_it_already_copied(runtime_fix, tmp_path, monkeypatch):
    """An antivirus that truncates a carried DLL has to be re-copied, not skipped."""
    source = tmp_path / "System32"
    destination = tmp_path / "release" / "python"
    source.mkdir()
    destination.mkdir(parents=True)
    for name in runtime_fix.DLLS:
        (source / name).write_bytes(b"MZ" + bytes(4000))
        (destination / name).write_bytes(b"MZ")
    monkeypatch.setattr(runtime_fix, "loadable", lambda name: True)

    copied, _ = runtime_fix.install(destination, source)
    assert len(copied) == len(runtime_fix.DLLS)
    assert (destination / runtime_fix.DLLS[0]).stat().st_size > 2


def test_the_dlls_are_the_ones_torchs_own_library_imports(runtime_fix):
    """The list has to track what c10.dll actually asks for, not what a blog post says.

    The embeddable Python already ships two of them, so a missing name here is the
    WinError 126 the recipient meets next month.
    """
    c10 = Path(sys.executable).parent.parent / "Lib" / "site-packages" / "torch" / "lib" / "c10.dll"
    if not c10.is_file():
        pytest.skip("torch is not installed in this interpreter")
    imports = c10.read_bytes().lower()
    for name in runtime_fix.DLLS:
        assert name.encode() in imports, name


# ----------------------------------------------------------------- setup report

def test_requirements_are_all_named_in_the_setup_report(setup):
    listed = {row["package"] for row in setup.packages()}
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for line in text.splitlines():
        name = line.split("#")[0].strip(" \t")
        if not name:
            continue
        assert name.split("[")[0].split(">=")[0].strip() in listed, name


def test_a_package_that_is_not_there_is_reported_missing(setup, monkeypatch):
    monkeypatch.setattr(setup, "REQUIRED", (("definitely_not_installed_xyz", "definitely-not-installed-xyz"),))
    row = setup.packages()[0]
    assert row == {"package": "definitely-not-installed-xyz", "version": "", "state": "missing"}


def test_the_setup_command_exits_zero_only_when_nothing_is_missing(setup, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["check_setup.py", "--deps"])
    assert setup.main() == 0
    monkeypatch.setattr(setup, "REQUIRED", (("definitely_not_installed_xyz", "definitely-not-installed-xyz"),))
    assert setup.main() == 1
    assert "definitely-not-installed-xyz" in capsys.readouterr().out


# -------------------------------------------------------------------- wheels

def test_the_offline_bundle_is_fetched_for_this_interpreter_by_default(wheels):
    cmd = wheels.command(None)
    assert "--no-index" not in cmd and "--platform" not in cmd
    assert cmd[:3] == [sys.executable, "-m", "pip"] and cmd[3] == "download"


def test_another_python_version_is_cross_fetched_for_windows(wheels):
    target = "3.11" if wheels.current() != "3.11" else "3.12"
    cmd = wheels.command(target)
    assert cmd[cmd.index("--platform") + 1] == "win_amd64"
    assert cmd[cmd.index("--python-version") + 1] == target
    assert "--only-binary" in cmd


# ------------------------------------------------------------------- integrity

def test_a_release_records_what_it_shipped_and_proves_it_unchanged(tmp_path):
    from app import integrity

    folder = tmp_path / "build"
    folder.mkdir()
    (folder / "app").mkdir()
    (folder / "app" / "main.pyc").write_bytes(b"\xe3\x00\x00\x00")
    (folder / "MANIFEST.sha256").write_text("stale", encoding="utf-8")

    integrity.write(folder, [folder / "app" / "main.pyc"], root=folder)
    assert integrity.verify(folder) == []

    (folder / "app" / "main.pyc").write_bytes(b"\xe3\x00\x00\x01")
    assert integrity.verify(folder) == ["app/main.pyc was changed"]

    (folder / "app" / "main.pyc").unlink()
    assert integrity.verify(folder) == ["app/main.pyc is missing"]


def test_a_checkout_with_no_manifest_is_quiet(tmp_path):
    from app import integrity

    assert integrity.entries(tmp_path) == []
    assert integrity.verify(tmp_path) == []


def test_the_manifest_is_human_readable(tmp_path):
    from app import integrity

    folder = tmp_path / "build"
    (folder / "app").mkdir(parents=True)
    (folder / "app" / "a.pyc").write_bytes(b"abc")
    manifest = integrity.write(folder, [folder / "app" / "a.pyc"], root=folder)
    lines = manifest.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("# ")
    digest, size, name = lines[3].split("\t")
    assert (size, name) == ("3", "app/a.pyc")
    assert len(digest) == 64


# ----------------------------------------------------------------- release build

@pytest.fixture(scope="module")
def release(tmp_path_factory):
    build_release = load("build_release")
    destination = tmp_path_factory.mktemp("release") / "Face-Attendance"
    assert build_release.build(destination, runtime=False, wheels=False, keep_data=False,
                               embed_zip=None) == 0
    return build_release, destination


def test_a_release_ships_bytecode_and_no_source(release):
    _, destination = release
    assert (destination / "app" / "main.pyc").is_file()
    assert not list(destination.rglob("*.py")), "a release must not contain readable source"
    assert (destination / "app" / "integrity.pyc").is_file()


def test_a_release_can_heal_its_own_c_runtime(release):
    """The laptop it lands on may never have had the redistributable installed."""
    build_release, destination = release
    assert (destination / "scripts" / "fix_msvc_runtime.pyc").is_file()
    launcher = (destination / "start.bat").read_text(encoding="utf-8")
    assert "fix_msvc_runtime.pyc" in launcher


def test_the_release_note_says_what_it_carries_for_the_c_runtime(tmp_path):
    """RELEASE.txt is the first thing a recipient reads about a build that will not load."""
    builder = load("build_release")
    (tmp_path / "with").mkdir()
    (tmp_path / "without").mkdir()
    builder.write_note(tmp_path / "with", runtime=True, carried=3)
    carried = (tmp_path / "with" / "RELEASE.txt").read_text(encoding="utf-8")
    assert "Visual C++" in carried
    assert "uniform model" in carried

    builder.write_note(tmp_path / "without", runtime=False)
    plain = (tmp_path / "without" / "RELEASE.txt").read_text(encoding="utf-8")
    assert "start.bat checks the runtime" in plain


def test_a_bundled_interpreter_is_given_the_runtime_to_carry(tmp_path, monkeypatch):
    """--with-runtime puts the three DLLs next to python.exe and beside torch's own."""
    builder = load("build_release")
    runtime = tmp_path / "python"
    torch_lib = runtime / "Lib" / "site-packages" / "torch" / "lib"
    torch_lib.mkdir(parents=True)
    origin = tmp_path / "System32"
    origin.mkdir()
    for name in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"):
        (origin / name).write_bytes(b"MZ")
    stub = types.SimpleNamespace(DLLS=("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"),
                                 system_folder=lambda: origin)
    monkeypatch.setattr(builder, "import_module", lambda name: stub)

    assert builder.carry_msvc_runtime(runtime) == 3
    for name in stub.DLLS:
        assert (runtime / name).is_file()
        assert (torch_lib / name).is_file()


def test_a_release_leaves_out_the_developer_parts(release):
    _, destination = release
    for folder in ("tests", "datasets", "training"):
        assert not (destination / folder).exists()
    assert not (destination / ".venv").exists()


def test_a_release_starts_with_empty_records(release):
    _, destination = release
    assert not list((destination / "data" / "databases").glob("*"))
    assert not list((destination / "data" / "keys").glob("*"))
    assert (destination / "data" / "README.txt").is_file()


def test_a_release_launches_itself_without_installing_anything(release):
    build_release, destination = release
    launcher = (destination / "start.bat").read_text(encoding="utf-8")
    assert build_release.python_tag() in launcher
    assert "FAIL 702" in launcher  # the "wrong Python version" answer
    assert "uvicorn app.main:app" in launcher


@pytest.fixture(scope="module")
def launcher_text():
    """Both launchers, so a rule that belongs in one belongs in the other too."""
    return (ROOT / "start.bat").read_text(encoding="utf-8"), load("build_release").LAUNCHER


def test_the_release_launcher_asks_the_machine_before_it_downloads():
    """An under-spec laptop should not fetch 700 MB and only then be turned away."""
    launcher = load("build_release").LAUNCHER
    assert launcher.index(":machine") < launcher.index(":install_online")
    assert "check_machine_spec.pyc" in launcher[:launcher.index(":deps")]


def test_the_setup_launcher_checks_the_machine_first(launcher_text):
    dev = launcher_text[0]
    assert dev.index("Can this laptop run it") < dev.index("Dependencies")
    assert dev.index("Can this laptop run it") < dev.index(":install")


def test_a_slow_connection_needs_nobody_to_press_anything(launcher_text):
    """The complaint was having to run it again: the ladder goes back on its own."""
    for text in launcher_text:
        assert "choice /C ROQ" not in text
        assert "MAX_ROUNDS=0" in text
        assert "import time;time.sleep" in text
        # pip can exit on a warning with every package usable, so the imports decide
        assert "check_setup.py" in text or "check_setup.pyc" in text


def test_the_server_only_starts_after_every_check_passed(launcher_text):
    for text in launcher_text:
        assert text.index("uvicorn app.main:app") > text.index("MAX_ROUNDS=0")


def test_a_fresh_release_passes_its_own_check(release):
    from app import integrity

    _, destination = release
    assert integrity.verify(destination) == []


def test_a_release_carries_every_weight_the_first_run_checks(release):
    """The release launcher runs download_models, so its weights must already be there."""
    _, destination = release
    for relative in ("models/face/face_detection_yunet_2023mar.onnx",
                     "models/face/face_embedding_arcface_w600k_mbf.onnx",
                     "models/uniform/uniform_best.pt",
                     "models/pretrained/yolo11n.pt"):
        assert (destination / relative).is_file(), relative


def test_the_copied_documents_adapt_their_commands(release):
    """A release folder is not the source tree, and its README has to say so."""
    builder, destination = release
    readme = (destination / "README.md").read_text(encoding="utf-8")
    troubleshooting = (destination / "TROUBLESHOOTING.md").read_text(encoding="utf-8")
    assert readme.startswith(builder.DOC_HEADER)
    assert troubleshooting.startswith(builder.DOC_HEADER)
    assert "FAIL 7" in readme  # the codes that header points at really exist


def test_a_tampered_release_refuses_to_run(release):
    from app import integrity

    _, destination = release
    (destination / "static" / "styles.css").write_text("/* edited */", encoding="utf-8")
    problems = integrity.verify(destination)
    assert "static/styles.css was changed" in problems
    (destination / "app" / "main.pyc").unlink()
    assert any("app/main.pyc is missing" in problem for problem in integrity.verify(destination))


# ------------------------------------------------------------- startup switches

def test_an_unset_warm_up_switch_leaves_the_models_loading(monkeypatch):
    """FRS_SKIP_WARMUP only means "skip" when it is actually set.

    Reading an absent variable as on left a released kiosk answering every status
    call with recognition_available false until someone enrolled a face.
    """
    import importlib

    from app import config

    monkeypatch.delenv("FRS_SKIP_WARMUP", raising=False)
    importlib.reload(config)
    assert config.SKIP_WARMUP is False

    monkeypatch.setenv("FRS_SKIP_WARMUP", "1")
    importlib.reload(config)
    assert config.SKIP_WARMUP is True

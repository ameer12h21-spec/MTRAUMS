from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

from . import config

REQUIRED_MODULES = ("cv2", "numpy", "onnxruntime", "PIL", "cryptography")


def _module_state() -> dict[str, bool]:
    return {name: importlib.util.find_spec(name) is not None for name in REQUIRED_MODULES}


def _model_entry(path: Path) -> dict[str, Any]:
    return {"path": str(path), "ok": path.is_file(),
            "size_mb": round(path.stat().st_size / 1e6, 2) if path.is_file() else 0}


def inspect_environment(data_path: Path, key_path: Path, database_path: Path) -> dict[str, Any]:
    modules = _module_state()
    models = {
        "yunet": _model_entry(config.YUNET_MODEL),
        "arcface": _model_entry(config.ARCFACE_MODEL),
        "uniform": _model_entry(config.UNIFORM_MODEL),
    }
    return {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "data_folder": {"ok": data_path.is_dir(), "path": str(data_path)},
        "database": {"ok": database_path.is_file(), "path": str(database_path)},
        "encryption_key": {"ok": key_path.is_file(), "path": str(key_path)},
        "ml_modules": modules,
        "models": models,
        "recognition_dependencies_ready": all(item["ok"] for name, item in models.items() if name != "uniform")
                                         and all(modules.values()),
        "engine": config.EMBEDDING_VERSION,
    }


def repair_local_state(database: Any, data_path: Path, active_database_file: Path, key_path: Path) -> list[str]:
    repaired: list[str] = []
    if database.path.exists() and not key_path.exists():
        raise RuntimeError("Encryption key is missing; restore data/keys/attendance.key from the matching "
                           "backup before repairing.")
    if not data_path.exists():
        data_path.mkdir(parents=True, exist_ok=True)
        repaired.append("created data folder")
    config.ensure_dirs()
    if not active_database_file.exists():
        active_database_file.parent.mkdir(parents=True, exist_ok=True)
        active_database_file.write_text('{"filename": "' + database.path.name + '"}', encoding="utf-8")
        repaired.append("created active database marker")
    database.initialize()
    repaired.append("verified database schema, settings, and encryption key")
    for name, path in (("yunet", config.YUNET_MODEL), ("arcface", config.ARCFACE_MODEL)):
        if not path.is_file():
            repaired.append(f"{name} weight is still missing at {path} - run scripts/download_models.py")
    if not config.UNIFORM_MODEL.is_file():
        repaired.append(f"uniform weight is still missing at {config.UNIFORM_MODEL} - see training/README.md")
    return repaired


def recommendations(report: dict[str, Any]) -> list[str]:
    actions: list[str] = []
    if not report["data_folder"]["ok"]:
        actions.append("The data folder is missing; run the local repair action or restart the application.")
    if not report["database"]["ok"]:
        actions.append("The selected database is missing; select an existing .db file or restore a backup.")
    if not report["encryption_key"]["ok"]:
        actions.append("The encryption key is missing; restore data/keys/attendance.key from the matching backup.")
    missing = [name for name, available in report["ml_modules"].items() if not available]
    if missing:
        actions.append("Install the requirements in this same virtual environment; missing modules: "
                       + ", ".join(missing) + ".")
    for name, model in report.get("models", {}).items():
        if model["ok"]:
            continue
        if name == "uniform":
            actions.append(f"Uniform weight is missing at {model['path']}; train or copy one in - "
                           "see training/README.md.")
        else:
            actions.append(f"Face model '{name}' is missing at {model['path']}; run scripts/download_models.py.")
    if not report.get("recognition_available", True):
        actions.append("The face engine did not load; check /api/status for the exact error.")
    uniform = report.get("uniform", {})
    if uniform and not uniform.get("available"):
        actions.append("Uniform detection is unavailable: " + (uniform.get("error") or "model not loaded")
                       + f". Expected weight: {config.UNIFORM_MODEL.relative_to(config.BASE_DIR)}.")
    if report.get("needs_reenrollment"):
        actions.append(f"{report['needs_reenrollment']} active student(s) still hold legacy face data and must "
                       "be re-enrolled once with the new engine.")
    if report.get("unreadable_templates"):
        actions.append(f"{report['unreadable_templates']} active student(s) hold face templates written with a "
                       "different encryption key. Their records open, but the kiosk cannot recognise them until "
                       "they are re-enrolled here, or until data/keys/attendance.key from the computer that "
                       "enrolled them is copied across.")
    return actions

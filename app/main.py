from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import secrets
import shutil
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import cv2
import numpy as np
from fastapi import (Cookie, Depends, FastAPI, File, Form, HTTPException, Query, Request,
                     UploadFile, WebSocket, WebSocketDisconnect)
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, ValidationError, field_validator

from . import config, evidence, face_engine, integrity, kiosk_session, mailer, reports
from .database import Database
from .diagnostics import inspect_environment, recommendations, repair_local_state
from .face_engine import FaceEngine, draw_face_box
from .mailer import MailQueue, Notice
from .pipeline import MATCHED, Gallery, Pipeline, anchor_face_box
from .security import (hash_password, hash_token, new_session_token, password_is_valid,
                       verify_password)
from .uniform import (CLASS_LABELS, COVERAGE_RANK, STATUS_RANK, UNIFORM_CLASSES, UniformDetector,
                      overall_status_of, reason_of)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("attendance")

BASE_DIR = config.BASE_DIR
DATA_DIR = config.DATA_DIR


def data_dir() -> Path:
    """The folder holding the SQLite files - created on demand."""
    config.ensure_dirs()
    return config.DATABASES_DIR


def configured_database_path() -> Path:
    environment_path = os.getenv("FACE_DB_PATH")
    if environment_path:
        return Path(environment_path)
    data_dir()
    default = config.DATABASES_DIR / "attendance.db"
    if config.ACTIVE_DATABASE_FILE.exists():
        try:
            name = json.loads(config.ACTIVE_DATABASE_FILE.read_text(encoding="utf-8")).get("filename", "")
            candidate = config.DATABASES_DIR / Path(name).name
            if candidate.suffix == ".db" and candidate.exists():
                return candidate
        except (OSError, TypeError, ValueError):
            pass
        # The marker points at a deleted file. Pick the documented default rather
        # than whatever happens to have been written to most recently.
        if not default.exists():
            existing = sorted(config.DATABASES_DIR.glob("*.db"), key=lambda path: path.name.lower())
            if existing:
                return existing[0]
    return default


def remember_database(path: Path) -> None:
    # FACE_DB_PATH outranks the marker, so rewriting the marker under it would be
    # pointless - and would repoint a real installation at a throw-away test database.
    if os.getenv("FACE_DB_PATH"):
        return
    config.ACTIVE_DATABASE_FILE.write_text(json.dumps({"filename": path.name}, indent=2), encoding="utf-8")


DATABASE = Database(configured_database_path())
remember_database(DATABASE.path)
ENGINE = FaceEngine()
UNIFORM = UniformDetector(config.UNIFORM_MODEL)
PIPELINE = Pipeline(ENGINE, UNIFORM, DATABASE)
# Sending happens off the scan path; one thread is plenty for a kiosk. A callable
# is passed because switch_database() rebinds DATABASE at runtime.
MAILER = MailQueue(lambda: DATABASE)
# One worker: the models are not reentrant and a kiosk only needs the newest frame.
INFERENCE: ThreadPoolExecutor | None = None
# The kiosk holds one student at a time and builds that student's uniform verdict from
# every frame it sees, then saves and mails the finished verdict. Every callback below
# is an indirection because switch_database() rebinds DATABASE at runtime, and a
# function object captured at import time would keep writing to the old file.
SESSION = kiosk_session.KioskSessionManager(
    save=lambda verdict: save_session_verdict(verdict),
    mail=lambda row_id: queue_daily_mail(row_id),
    audit=lambda action, detail: audit("attendance-kiosk", action, detail),
    limits=lambda: session_limits(),
    mark=lambda row_id, similarity: mark_session_attendance(row_id, similarity))


def guard_release() -> None:
    """Refuse to run a build whose code or weights were changed after it shipped.

    A development checkout holds no MANIFEST.sha256, so this returns at once there.
    """
    problems = integrity.verify(BASE_DIR)
    if not problems:
        return
    print("\n  This build is not the one that was shipped, so it will not run.\n"
          "  Changed or missing since it was built:\n"
          + "\n".join(f"    - {problem}" for problem in problems[:12])
          + "\n  Restore the folder from the original copy of the release.\n", file=sys.stderr)
    log.error("Release integrity check failed: %s", "; ".join(problems[:12]))
    raise SystemExit(70)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Create the administrator on first run and prime the models off the UI thread."""
    global INFERENCE
    guard_release()
    INFERENCE = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
    initial = ensure_default_admin()
    if initial:
        log.warning("Created administrator 'admin' with initial password %s "
                    "(written to a note in %s)", initial, DATABASE.path.parent)
    moved = evidence.migrate(DATABASE, config.EVIDENCE_DIR)
    if moved:
        log.info("Put %d evidence photo(s) from %s into the database", moved, config.EVIDENCE_DIR)
    MAILER.sync()
    MAILER.start()
    if not config.SKIP_WARMUP:
        threading.Thread(target=background_warmup, daemon=True).start()
    yield
    MAILER.stop()
    INFERENCE.shutdown(wait=False)
    INFERENCE = None


app = FastAPI(title=f"{config.PRODUCT_NAME} ({config.PRODUCT_SHORT})", version=config.RELEASE_VERSION,
              docs_url=None, redoc_url=None, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")
config.ensure_dirs()

ENROLLMENT_POSES = ("center", "left", "right", "up", "down")
ENROLLMENT_POSE_SET = set(ENROLLMENT_POSES)
# Downloaded backups pile up in data/backups; only this many are kept.
BACKUP_KEEP = 20


def now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def audit(actor: str, action: str, detail: str = "") -> None:
    DATABASE.execute("INSERT INTO audit_logs(actor, action, detail) VALUES (?, ?, ?)",
                     (actor, action, detail[:500]))


# --------------------------------------------------------------------- requests
class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)
    # Optional because every database holds its own administrator password: the
    # operator picks the file on the login page before authenticating.
    database: str | None = Field(default=None, max_length=64)


class PasswordRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=1, max_length=128)


class StudentRequest(BaseModel):
    student_id: str = Field(min_length=1, max_length=32)
    full_name: str = Field(min_length=2, max_length=120)
    department: str = Field(default="", max_length=120)
    email: str = Field(default="", max_length=160)

    @field_validator("student_id", "full_name", "department", "email", mode="before")
    @classmethod
    def strip_values(cls, value):
        return value.strip() if isinstance(value, str) else value


class StudentUpdateRequest(StudentRequest):
    pass


class SettingsRequest(BaseModel):
    recognition_threshold: float = Field(ge=config.FACE_MATCH_MIN, le=config.FACE_MATCH_MAX)
    session_minutes: int = Field(ge=15, le=480)
    # Optional so a form that has not been refreshed cannot silently reset the
    # kiosk's timings; the dashboard's Settings page always sends all three.
    kiosk_session_seconds: int | None = Field(default=None, ge=10, le=180)
    kiosk_session_hold_seconds: int | None = Field(default=None, ge=1, le=20)
    kiosk_session_reset_seconds: int | None = Field(default=None, ge=1, le=20)


class UniformSettingsRequest(BaseModel):
    evidence_enabled: bool
    live_uniform_enabled: bool = True


class EmailSettingsRequest(BaseModel):
    enabled: bool
    attach_evidence: bool
    # Optional so a form that has not been refreshed cannot silently change how often
    # every student is mailed; the dashboard's Delivery panel always sends it.
    frequency: str | None = None

    @field_validator("frequency", mode="before")
    @classmethod
    def check_frequency(cls, value: object) -> str | None:
        if value in (None, ""):
            return None
        text = str(value).strip().lower()
        if text not in config.EMAIL_FREQUENCIES:
            raise ValueError("Choose either daily or every_visit.")
        return text


class EmailConnectionRequest(BaseModel):
    smtp_host: str = Field(default="", max_length=255)
    smtp_port: int = Field(default=587, ge=1, le=65535)
    use_starttls: bool = True
    smtp_user: str = Field(default="", max_length=255)
    email_from: str = Field(default="", max_length=160)
    # Blank means "keep the password that is already stored".
    smtp_password: str = Field(default="", max_length=256)

    @field_validator("smtp_host", "smtp_user", "email_from", "smtp_password", mode="before")
    @classmethod
    def clean_text(cls, value):
        if isinstance(value, str):
            value = value.strip()
            if any(character in value for character in ("\r", "\n", "\x00")):
                raise ValueError("Mail settings cannot contain newlines.")
        return value

    @field_validator("smtp_host")
    @classmethod
    def clean_host(cls, value):
        if value and not re.fullmatch(r"[A-Za-z0-9._-]{1,255}", value):
            raise ValueError("Enter a mail server name such as smtp.gmail.com.")
        return value

    @field_validator("email_from")
    @classmethod
    def clean_from(cls, value):
        if value and not mailer.valid_address(value):
            raise ValueError("The sender address is not a single valid e-mail address.")
        return value


class EmailTestRequest(BaseModel):
    address: str = Field(min_length=5, max_length=160)

    @field_validator("address", mode="before")
    @classmethod
    def clean_address(cls, value):
        return value.strip() if isinstance(value, str) else value


class EmailSendRequest(BaseModel):
    student_pk: int
    # Empty means today; any other value re-sends a stored day from the records.
    date: str = Field(default="", max_length=10)

    @field_validator("date", mode="before")
    @classmethod
    def clean_date(cls, value):
        if not isinstance(value, str):
            return value
        value = value.strip()
        if value and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError("Date must look like 2026-10-16.")
        return value


class DatabaseRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)

    @field_validator("name", mode="before")
    @classmethod
    def clean_name(cls, value):
        if not isinstance(value, str):
            return value
        value = value.strip()
        if value.lower().endswith(".db"):
            value = value[:-3]
        if not all(character.isalnum() or character in "-_" for character in value) or not value:
            raise ValueError("Database name may contain only letters, numbers, hyphens, and underscores.")
        return value


# ---------------------------------------------------------------------- startup
def admin_note(folder: Path, stem: str) -> Path:
    """The file a database's first administrator password is written to.

    The shared note is used until something already owns it. After that every new
    database gets a note of its own, because "create a database from the login page"
    is the way back in for an operator who has forgotten a password - and the answer
    to that must not be the file they were hoping to find their old password in.
    """
    shared = folder / "initial-admin-password.txt"
    return shared if not shared.exists() else folder / f"{stem}-initial-admin-password.txt"


def ensure_default_admin() -> str | None:
    if DATABASE.one("SELECT id FROM admins LIMIT 1"):
        return None
    provided = os.getenv("FRS_ADMIN_PASSWORD")
    password = provided or f"Mtr-{secrets.token_hex(4)}"
    DATABASE.execute("INSERT INTO admins(username, password_hash) VALUES (?, ?)",
                     ("admin", hash_password(password)))
    # Written beside the database it belongs to, so a temporary FACE_DB_PATH cannot
    # overwrite the credentials of the installation in data/.
    marker = admin_note(DATABASE.path.parent, DATABASE.path.stem)
    marker.write_text(
        "Administrator credentials created with this database.\n"
        "Change them from Settings > Security whenever you like; nothing forces it.\n"
        f"username: admin\npassword: {password}\n",
        encoding="utf-8",
    )
    return password


def background_warmup() -> None:
    try:
        PIPELINE.warmup()
        log.info("Engines ready: face=%s uniform=%s", ENGINE.available, UNIFORM.available)
        # The reason an engine stayed down belongs on the console the operator is reading,
        # not only inside a JSON status call they have to think to make.
        for message in (ENGINE.error, UNIFORM.error):
            if message:
                log.warning("%s", message)
    except Exception:
        log.exception("Engine warm-up failed")


@app.middleware("http")
async def request_limits(request: Request, call_next):
    try:
        length = int(request.headers.get("content-length", 0))
    except ValueError:
        return JSONResponse({"detail": "Malformed request."}, status_code=400)
    if length > 12 * 1024 * 1024:
        return JSONResponse({"detail": "Request too large."}, status_code=413)
    return await call_next(request)


# ------------------------------------------------------------------------ auth
def session_admin(session_cookie: str | None = Cookie(default=None, alias="attendance_session")) -> dict[str, Any]:
    if not session_cookie:
        raise HTTPException(status_code=401, detail="Authentication required.")
    row = DATABASE.one(
        "SELECT a.id, a.username, s.expires_at FROM sessions s "
        "JOIN admins a ON a.id=s.admin_id WHERE s.token_hash=? AND s.expires_at > ?",
        (hash_token(session_cookie), now().isoformat()),
    )
    if not row:
        raise HTTPException(status_code=401, detail="Session expired. Please sign in again.")
    return dict(row)


LOGIN_ATTEMPTS: dict[str, list[float]] = {}
LOGIN_WINDOW = timedelta(minutes=5)
LOGIN_LIMIT = 8


def guard_brute_force(key: str) -> None:
    cutoff = now() - LOGIN_WINDOW
    attempts = [stamp for stamp in LOGIN_ATTEMPTS.get(key, []) if stamp > cutoff]
    if len(attempts) >= LOGIN_LIMIT:
        raise HTTPException(status_code=429, detail="Too many failed sign-in attempts. Wait five minutes.")
    attempts.append(now())
    LOGIN_ATTEMPTS[key] = attempts


def resolve_database_target(name: str) -> Path:
    """Map a user-supplied database name onto an existing file inside the data folder."""
    clean = name.strip()
    if clean.lower().endswith(".db"):
        clean = clean[:-3]
    if not clean or not all(character.isalnum() or character in "-_" for character in clean):
        raise HTTPException(status_code=400,
                            detail="Database name may contain only letters, numbers, hyphens, and underscores.")
    target = data_dir() / f"{clean}.db"
    if not target.exists():
        raise HTTPException(status_code=404, detail="Database file not found in the data folder.")
    return target


def peek_admin(path: Path, username: str) -> sqlite3.Row | None:
    """Read an administrator without initialising the database.

    A rejected sign-in must never migrate, re-encrypt, or otherwise touch a
    database the operator only tried to open.
    """
    try:
        with sqlite3.connect(path, timeout=5) as connection:
            connection.row_factory = sqlite3.Row
            return connection.execute("SELECT id, username, password_hash "
                                      "FROM admins WHERE username=?", (username,)).fetchone()
    except sqlite3.Error:
        return None


def audit_login_failure(path: Path | None, actor: str, detail: str = "") -> None:
    """Record a rejected sign-in in the database it was aimed at."""
    try:
        if path is None:
            audit(actor, "login_failed", detail)
            return
        with sqlite3.connect(path, timeout=5) as connection:
            connection.execute("INSERT INTO audit_logs(actor, action, detail) VALUES (?, ?, ?)",
                                 (actor[:64], "login_failed", detail[:500]))
    except sqlite3.Error:
        log.warning("Could not write login_failed audit entry")


@app.post("/api/auth/login")
def login(payload: LoginRequest, request: Request) -> JSONResponse:
    username = payload.username.strip()
    key = f"{request.client.host if request.client else 'unknown'}|{username}"
    guard_brute_force(key)

    target = resolve_database_target(payload.database) if payload.database and payload.database.strip() else None
    switched = False
    if target and target.resolve() != DATABASE.path.resolve():
        candidate = peek_admin(target, username)
        if not candidate or not verify_password(payload.password, candidate["password_hash"]):
            audit_login_failure(target, username, f"database={target.name}")
            raise HTTPException(status_code=401, detail="Invalid username or password for that database.")
        switch_database(target)
        switched = True

    row = DATABASE.one("SELECT * FROM admins WHERE username=?", (username,))
    if not row or not verify_password(payload.password, row["password_hash"]):
        audit_login_failure(target, username, f"database={DATABASE.path.name}")
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    LOGIN_ATTEMPTS.pop(key, None)
    token = new_session_token()
    minutes = int(DATABASE.setting("session_minutes", "60") or 60)
    DATABASE.execute("DELETE FROM sessions WHERE expires_at <= ?", (now().isoformat(),))
    DATABASE.execute("INSERT INTO sessions(token_hash, admin_id, expires_at) VALUES (?, ?, ?)",
                     (hash_token(token), row["id"], (now() + timedelta(minutes=minutes)).isoformat()))
    if switched:
        audit(row["username"], "database_selected", f"{target.name} (chosen at sign-in)")
    audit(row["username"], "login", DATABASE.path.name)

    result = JSONResponse({"username": row["username"], "database": DATABASE.path.name})
    result.set_cookie("attendance_session", token, httponly=True, samesite="strict",
                      secure=False, max_age=minutes * 60)
    return result


@app.post("/api/auth/logout")
def logout(session_cookie: str | None = Cookie(default=None, alias="attendance_session")) -> JSONResponse:
    if session_cookie:
        DATABASE.execute("DELETE FROM sessions WHERE token_hash=?", (hash_token(session_cookie),))
    result = JSONResponse({"ok": True})
    result.delete_cookie("attendance_session")
    return result


@app.get("/api/auth/me")
def auth_me(admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    return {"username": admin["username"], "database": DATABASE.path.name}


@app.post("/api/auth/change-password")
def change_password(payload: PasswordRequest, admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    stored = DATABASE.one("SELECT password_hash FROM admins WHERE id=?", (admin["id"],))
    if not stored or not verify_password(payload.current_password, stored["password_hash"]):
        raise HTTPException(status_code=400, detail="Current password is incorrect.")
    valid, message = password_is_valid(payload.new_password)
    if not valid:
        raise HTTPException(status_code=400, detail=message)
    DATABASE.execute("UPDATE admins SET password_hash=? WHERE id=?",
                     (hash_password(payload.new_password), admin["id"]))
    audit(admin["username"], "password_changed")
    return {"ok": True}


# ----------------------------------------------------------------------- pages
@app.get("/")
def index() -> FileResponse:
    return FileResponse(config.STATIC_DIR / "index.html")


@app.get("/login")
def login_page() -> FileResponse:
    return FileResponse(config.STATIC_DIR / "login.html")


@app.get("/dashboard")
def dashboard_page() -> FileResponse:
    return FileResponse(config.STATIC_DIR / "dashboard.html")


@app.get("/api/status")
def status() -> dict[str, Any]:
    return {
        "app": config.PRODUCT_NAME,
        "product": config.PRODUCT_SHORT,
        "version": config.RELEASE_VERSION,
        "recognition_available": ENGINE.available,
        "face_error": ENGINE.error,
        "uniform_available": UNIFORM.available,
        "uniform_error": UNIFORM.error,
        "offline": True,
        "database": DATABASE.path.name,
        "engines": {"face": config.EMBEDDING_VERSION, "uniform": UNIFORM.model_version},
        "live_uniform_enabled": DATABASE.setting("live_uniform_enabled", "1") == "1",
        "diagnostics": "/api/diagnostics",
    }


@app.get("/api/diagnostics")
def diagnostics(_: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    report = inspect_environment(DATA_DIR, Database._encryption_key_path(), DATABASE.path)
    report["recognition_available"] = ENGINE.available
    report["uniform"] = {"available": UNIFORM.available, "model": str(UNIFORM.model_path),
                         "error": UNIFORM.error, "classes": list(UNIFORM_CLASSES)}
    legacy = DATABASE.one("SELECT COUNT(*) AS total FROM students WHERE active=1 AND embedding_json IS NOT NULL "
                          "AND (embedding_version IS NULL OR embedding_version != ?)",
                          (config.EMBEDDING_VERSION,))
    report["needs_reenrollment"] = int(legacy["total"]) if legacy else 0
    report["unreadable_templates"] = PIPELINE.gallery.unreadable_templates()
    report["recommendations"] = recommendations(report)
    return report


@app.post("/api/diagnostics/repair")
def repair_diagnostics(admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    try:
        repaired = repair_local_state(DATABASE, DATA_DIR, config.ACTIVE_DATABASE_FILE,
                                      Database._encryption_key_path())
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    PIPELINE.warmup()
    report = inspect_environment(DATA_DIR, Database._encryption_key_path(), DATABASE.path)
    report["recognition_available"] = ENGINE.available
    report["repaired"] = repaired
    report["recommendations"] = recommendations(report)
    audit(admin["username"], "diagnostics_repaired", ", ".join(repaired))
    return report


# -------------------------------------------------------------------- students
def _sample_poses(row) -> list[str]:
    try:
        return sorted(json.loads(DATABASE.decrypt_text(row["enrollment_samples_json"]) or "{}"))
    except (TypeError, ValueError):
        return []


@app.get("/api/students")
def list_students(_: dict[str, Any] = Depends(session_admin)) -> list[dict[str, Any]]:
    rows = DATABASE.all(
        "SELECT id, student_id, full_name, department, email, enrolled_at, pose_count, "
        "embedding_version, embedding_json, enrollment_samples_json, accuracy_samples_json, created_at "
        "FROM students WHERE active=1 ORDER BY full_name")
    result = []
    for row in rows:
        student = dict(row)
        student.pop("embedding_json", None)
        student.pop("enrollment_samples_json", None)
        student["sample_poses"] = _sample_poses(row)
        student["sample_count"] = len(student["sample_poses"])
        try:
            student["accuracy_samples"] = len(json.loads(DATABASE.decrypt_text(row["accuracy_samples_json"]) or "[]"))
        except (TypeError, ValueError):
            student["accuracy_samples"] = 0
        student.pop("accuracy_samples_json", None)
        # Matches the /api/diagnostics count: only stored vectors can be legacy,
        # so a student who has not enrolled yet is not "needing re-enrolment".
        student["needs_reenrollment"] = bool(row["embedding_json"]) and (
            row["embedding_version"] != config.EMBEDDING_VERSION)
        result.append(student)
    return result


@app.get("/api/students/archived")
def list_archived_students(_: dict[str, Any] = Depends(session_admin)) -> list[dict[str, Any]]:
    return [dict(row) for row in DATABASE.all(
        "SELECT id, student_id, full_name, department, email, enrolled_at, archived_at "
        "FROM students WHERE active=0 ORDER BY archived_at DESC")]


@app.get("/api/students/{student_pk}/profile")
def student_profile(student_pk: int, _: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    row = DATABASE.one("SELECT * FROM students WHERE id=?", (student_pk,))
    if not row:
        raise HTTPException(status_code=404, detail="Student not found.")
    result = dict(row)
    result["sample_poses"] = _sample_poses(row)
    try:
        result["accuracy_samples"] = len(json.loads(DATABASE.decrypt_text(row["accuracy_samples_json"]) or "[]"))
    except (TypeError, ValueError):
        result["accuracy_samples"] = 0
    for hidden in ("embedding_json", "enrollment_samples_json", "accuracy_samples_json"):
        result.pop(hidden, None)
    result["needs_reenrollment"] = bool(row["embedding_json"]) and (
        row["embedding_version"] != config.EMBEDDING_VERSION)
    result["attendance"] = [dict(item) for item in DATABASE.all(
        "SELECT attendance_date, first_seen_at, confidence FROM attendance WHERE student_id=? "
        "ORDER BY attendance_date DESC", (student_pk,))]
    result["uniform_records"] = [dict(item) for item in DATABASE.all(
        "SELECT * FROM uniform_records WHERE student_id=? ORDER BY event_time DESC LIMIT 60", (student_pk,))]
    result["recognition_events"] = [dict(item) for item in DATABASE.all(
        "SELECT event_time, result, confidence, detail FROM recognition_events WHERE student_id=? "
        "ORDER BY event_time DESC LIMIT 100", (student_pk,))]
    return result


@app.post("/api/students")
def create_student(payload: StudentRequest, admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    try:
        student_pk = DATABASE.execute(
            "INSERT INTO students(student_id, full_name, department, email) VALUES (?, ?, ?, ?)",
            (payload.student_id, payload.full_name, payload.department, payload.email))
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Student ID already exists.") from None
    audit(admin["username"], "student_created", payload.student_id)
    return {"id": student_pk, **payload.model_dump(), "enrolled_at": None}


@app.put("/api/students/{student_pk}")
def update_student(student_pk: int, payload: StudentUpdateRequest,
                   admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    if not DATABASE.one("SELECT id FROM students WHERE id=?", (student_pk,)):
        raise HTTPException(status_code=404, detail="Student not found.")
    try:
        DATABASE.execute("UPDATE students SET student_id=?, full_name=?, department=?, email=?, updated_at=? WHERE id=?",
                         (payload.student_id, payload.full_name, payload.department, payload.email,
                          now().isoformat(), student_pk))
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Student ID already exists.") from None
    PIPELINE.gallery.invalidate()
    audit(admin["username"], "student_updated", str(student_pk))
    return {"ok": True, "id": student_pk, **payload.model_dump()}


@app.delete("/api/students/{student_pk}")
def archive_student(student_pk: int, admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    if not DATABASE.one("SELECT id FROM students WHERE id=?", (student_pk,)):
        raise HTTPException(status_code=404, detail="Student not found.")
    DATABASE.execute("UPDATE students SET active=0, archived_at=? WHERE id=?", (now().isoformat(), student_pk))
    PIPELINE.gallery.invalidate()
    audit(admin["username"], "student_archived", str(student_pk))
    return {"ok": True, "archived": True}


@app.post("/api/students/{student_pk}/restore")
def restore_student(student_pk: int, admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    if not DATABASE.one("SELECT id FROM students WHERE id=?", (student_pk,)):
        raise HTTPException(status_code=404, detail="Student not found.")
    DATABASE.execute("UPDATE students SET active=1, archived_at=NULL WHERE id=?", (student_pk,))
    PIPELINE.gallery.invalidate()
    audit(admin["username"], "student_restored", str(student_pk))
    return {"ok": True, "restored": True}


@app.delete("/api/students/{student_pk}/permanent")
def permanently_delete_student(student_pk: int, admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    student = DATABASE.one("SELECT student_id FROM students WHERE id=? AND active=0", (student_pk,))
    if not student:
        raise HTTPException(status_code=404, detail="Archived student not found.")
    removed = DATABASE.modify("DELETE FROM students WHERE id=?", (student_pk,))
    PIPELINE.gallery.invalidate()
    audit(admin["username"], "student_permanently_deleted", f"{student['student_id']} rows={removed}")
    return {"ok": True, "deleted": bool(removed)}


# ------------------------------------------------------------------ enrollment
@app.post("/api/vision/preview")
async def vision_preview(image: UploadFile = File(...),
                         _: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    """Detection-only helper used by the enrollment camera to draw live boxes."""
    content = await image.read()
    ENGINE.load()
    if not ENGINE.available:
        raise HTTPException(status_code=503, detail=ENGINE.error or "Face engine unavailable.")

    def run() -> dict[str, Any]:
        _, faces, width, height = ENGINE.detect_in_bytes(content, embed=False)
        return {"size": [width, height],
                "faces": [{"box": list(face.box), "normalized": face.normalized(width, height),
                           "score": round(face.score, 3), "quality": face.quality} for face in faces]}

    try:
        return await run_in_threadpool(run)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/students/{student_pk}/enroll")
async def enroll_student(student_pk: int, image: UploadFile = File(...),
                         pose: str = Form(default="center"),
                         admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    if pose not in ENROLLMENT_POSE_SET and pose != "accuracy":
        raise HTTPException(400, "Unsupported pose.")
    if not DATABASE.one("SELECT id FROM students WHERE id=?", (student_pk,)):
        raise HTTPException(status_code=404, detail="Student not found.")

    content = await image.read()
    try:
        encoding = await run_in_threadpool(PIPELINE.encode_enrollment, content)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    row = DATABASE.one("SELECT enrollment_samples_json, accuracy_samples_json, embedding_version "
                       "FROM students WHERE id=?", (student_pk,))
    if row["embedding_version"] == config.LEGACY_EMBEDDING_VERSION:
        # Mixing engines in one gallery produces meaningless similarities.
        DATABASE.execute("UPDATE students SET embedding_json=NULL, enrollment_samples_json=NULL, "
                         "accuracy_samples_json=NULL, pose_count=0, embedding_version=? WHERE id=?",
                         (config.EMBEDDING_VERSION, student_pk))
        PIPELINE.gallery.invalidate()
        row = DATABASE.one("SELECT enrollment_samples_json, accuracy_samples_json, embedding_version "
                           "FROM students WHERE id=?", (student_pk,))
    try:
        samples = json.loads(DATABASE.decrypt_text(row["enrollment_samples_json"]) or "{}")
    except (TypeError, ValueError):
        samples = {}
    if not isinstance(samples, dict):
        samples = {}
    vector = [round(float(value), 6) for value in encoding.tolist()]

    if pose == "accuracy":
        try:
            extra = json.loads(DATABASE.decrypt_text(row["accuracy_samples_json"]) or "[]")
        except (TypeError, ValueError):
            extra = []
        if not isinstance(extra, list):
            extra = []
        extra.append(vector)
        DATABASE.execute("UPDATE students SET accuracy_samples_json=?, embedding_version=?, updated_at=? WHERE id=?",
                         (DATABASE.encrypt_text(json.dumps(extra)), config.EMBEDDING_VERSION,
                          now().isoformat(), student_pk))
        PIPELINE.gallery.invalidate()
        audit(admin["username"], "student_accuracy_sample_added", str(student_pk))
        return {"ok": True, "accuracy_samples": len(extra), "complete": len(samples) >= 5,
                "message": f"Accuracy sample {len(extra)} saved."}

    samples[pose] = vector
    complete = set(samples) >= ENROLLMENT_POSE_SET
    stamp = now().isoformat()
    if complete:
        DATABASE.execute(
            "UPDATE students SET embedding_json=?, enrollment_samples_json=?, pose_count=?, "
            "embedding_version=?, enrolled_at=?, updated_at=? WHERE id=?",
            (DATABASE.encrypt_text(json.dumps(list(samples.values()))),
             DATABASE.encrypt_text(json.dumps(samples)), len(samples), config.EMBEDDING_VERSION,
             stamp, stamp, student_pk))
        message = "All five poses accepted. Enrollment is complete."
    else:
        DATABASE.execute("UPDATE students SET enrollment_samples_json=?, pose_count=?, embedding_version=?, updated_at=? WHERE id=?",
                         (DATABASE.encrypt_text(json.dumps(samples)), len(samples), config.EMBEDDING_VERSION,
                          stamp, student_pk))
        message = "Pose saved. Remaining: " + ", ".join(sorted(ENROLLMENT_POSE_SET - set(samples))) + "."
    PIPELINE.gallery.invalidate()
    audit(admin["username"], "student_enrolled", f"{student_pk}:{pose}")
    return {"ok": True, "student_id": student_pk, "complete": complete, "message": message}


# ----------------------------------------------------------------- recognition
def record_attendance(row_id: int, similarity: float) -> tuple[str, str, dict[str, Any]]:
    today = now().date().isoformat()
    student = DATABASE.one("SELECT student_id, full_name, department FROM students WHERE id=?", (row_id,))
    if not student:
        return "unknown", "Student record disappeared.", {}
    existing = DATABASE.one("SELECT id FROM attendance WHERE student_id=? AND attendance_date=?", (row_id, today))
    if existing:
        result, message = "repeat", "Already marked present today."
    else:
        DATABASE.execute("INSERT INTO attendance(student_id, attendance_date, first_seen_at, confidence) "
                         "VALUES (?, ?, ?, ?)", (row_id, today, now().isoformat(), round(similarity, 3)))
        result, message = "present", "Attendance recorded."
    DATABASE.execute("INSERT INTO recognition_events(result, student_id, confidence, detail) VALUES (?, ?, ?, ?)",
                     (result, row_id, round(similarity, 3), message))
    return result, message, dict(student)


def write_uniform_record(row_id: int, record: dict[str, Any], evidence_path: str | None) -> None:
    """Store one student's uniform row for today, folding this frame into it.

    A uniform is judged across frames - the badge in one, the shoes in another - so a
    frame that cannot see an item must not clear a mark an earlier frame earned. The
    merge uses the same ranking the session does: a colour violation outranks
    compliance, which outranks not being seen.
    """
    today = now().date().isoformat()
    model_version = str(record.get("model_version") or UNIFORM.model_version)
    if model_version == "unavailable":
        return
    existing = DATABASE.one("SELECT * FROM uniform_records WHERE student_id=? AND date(event_time)=?",
                            (row_id, today))
    coverage = str(record.get("coverage") or "unknown")
    statuses = {name: str(record.get(f"{name}_status") or "not_detected") for name in UNIFORM_CLASSES}
    try:
        confidence = json.loads(record.get("confidence_json") or "{}")
    except ValueError:
        confidence = {}
    try:
        colours = json.loads(record.get("colour_json") or "{}")
    except ValueError:
        colours = {}

    if existing is not None:
        for name in UNIFORM_CLASSES:
            before = existing[f"{name}_status"] or "not_detected"
            if STATUS_RANK.get(statuses[name], 0) <= STATUS_RANK.get(before, 0):
                statuses[name] = before
        if COVERAGE_RANK.get(existing["coverage"] or "unknown", 0) > COVERAGE_RANK.get(coverage, 0):
            coverage = existing["coverage"]
        try:
            confidence = {**json.loads(existing["confidence_json"] or "{}"), **confidence}
            colours = {**json.loads(existing["colour_json"] or "{}"), **colours}
        except (TypeError, ValueError):
            pass

    overall = overall_status_of(statuses, coverage, model_version)
    reason = "" if overall == "complete" else reason_of(
        [CLASS_LABELS[name] for name in UNIFORM_CLASSES if statuses[name] == "not_detected"],
        [f"{CLASS_LABELS[name]} is {reading.get('colour')}, expected {reading.get('expected')}"
         for name, reading in colours.items() if reading and not reading.get("ok")],
        partial_framing=coverage != "full_body")

    columns = ", ".join(f"{name}_status" for name in UNIFORM_CLASSES)
    placeholders = ", ".join("?" for _ in UNIFORM_CLASSES)
    status_values = [statuses[name] for name in UNIFORM_CLASSES]
    confidence_json = json.dumps(confidence, sort_keys=True)
    colour_json = json.dumps(colours, sort_keys=True)
    if existing is None:
        DATABASE.execute(
            f"INSERT INTO uniform_records(student_id, {columns}, overall_status, failure_reason, "
            "confidence_json, colour_json, evidence_image_path, model_version, coverage) "
            f"VALUES (?, {placeholders}, ?, ?, ?, ?, ?, ?, ?)",
            (row_id, *status_values, overall, reason, confidence_json, colour_json,
             evidence_path, model_version, coverage))
    else:
        DATABASE.execute(
            f"UPDATE uniform_records SET {', '.join(f'{name}_status=?' for name in UNIFORM_CLASSES)}, "
            "overall_status=?, failure_reason=?, confidence_json=?, colour_json=?, model_version=?, "
            "coverage=?, evidence_image_path=COALESCE(?, evidence_image_path) WHERE id=?",
            (*status_values, overall, reason, confidence_json, colour_json, model_version, coverage,
             evidence_path, existing["id"]))


def store_evidence(row_id: int, annotated: bytes | None) -> str | None:
    """Keep an annotated frame as the day's evidence photo, when evidence is enabled.

    The name is the student and the day, so the frames of one visit replace each other
    instead of piling up: a database holds one photo per student per day, which is
    exactly what the uniform record next to it describes.
    """
    if annotated is None or DATABASE.setting("uniform_evidence_enabled", "0") != "1":
        return None
    return evidence.store(DATABASE, f"{row_id}-{now():%Y-%m-%d}.jpg", row_id, annotated)


def annotated_frame(content: bytes, uniform_result, raw_faces, full_name: str) -> bytes | None:
    """The frame, boxed up, that a student's e-mail can be sent with."""
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    canvas = UNIFORM.annotate(image, uniform_result)
    for face in raw_faces:
        draw_face_box(canvas, face, full_name or "", True)
    ok, buffer = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buffer.tobytes() if ok else None


def store_uniform_result(row_id: int, uniform_result, annotated: bytes | None) -> None:
    write_uniform_record(row_id, uniform_result.as_record(), store_evidence(row_id, annotated))


def session_limits() -> kiosk_session.Limits:
    """The session's timings, read live so the dashboard can change them mid-class."""

    def number(key: str, fallback: float) -> float:
        try:
            return float(DATABASE.setting(key, str(fallback)))
        except (TypeError, ValueError):
            return fallback

    return kiosk_session.Limits(
        seconds=number("kiosk_session_seconds", config.KIOSK_SESSION_SECONDS),
        hold_seconds=number("kiosk_session_hold_seconds", config.KIOSK_SESSION_HOLD_SECONDS),
        reset_seconds=number("kiosk_session_reset_seconds", config.KIOSK_SESSION_RESET_SECONDS))


def mark_session_attendance(row_id: int, similarity: float) -> dict[str, Any]:
    """Take the lock: one attendance write, at the moment a session opens."""
    outcome, message, student = record_attendance(row_id, similarity)
    audit("attendance-kiosk", "recognition", f"{student.get('student_id', row_id)}:{outcome}")
    return {"result": outcome, "message": message, "student": student}


def save_session_verdict(verdict: kiosk_session.Verdict) -> None:
    write_uniform_record(verdict.row_id, {
        **{f"{name}_status": verdict.statuses[name] for name in UNIFORM_CLASSES},
        "coverage": verdict.coverage,
        "confidence_json": json.dumps(verdict.confidence, sort_keys=True),
        "colour_json": json.dumps(verdict.colours, sort_keys=True),
        "model_version": UNIFORM.model_version,
    }, store_evidence(verdict.row_id, verdict.evidence))


def build_notice(row_id: int, day: str | None = None) -> Notice | None:
    """Assemble what one student is told about one day, from the stored records."""
    student = DATABASE.one("SELECT id, student_id, full_name, department, email "
                           "FROM students WHERE id=?", (row_id,))
    if student is None:
        return None
    day = day or now().date().isoformat()
    attendance = DATABASE.one("SELECT first_seen_at, confidence FROM attendance "
                              "WHERE student_id=? AND attendance_date=?", (row_id, day))
    uniform = DATABASE.one("SELECT * FROM uniform_records WHERE student_id=? "
                           "AND date(event_time)=? ORDER BY id DESC LIMIT 1", (row_id, day))
    if attendance is None and uniform is None:
        return None
    marked_at = (attendance["first_seen_at"] if attendance else uniform["event_time"])
    attachment = (uniform["evidence_image_path"] if uniform is not None
                  and evidence.stored(DATABASE, uniform["evidence_image_path"]) else None)
    return Notice(
        address=(student["email"] or "").strip(),
        full_name=student["full_name"],
        student_id=student["student_id"],
        department=student["department"],
        send_date=day,
        marked_at=marked_at,
        student_pk=student["id"],
        confidence=float(attendance["confidence"]) if attendance else None,
        overall=uniform["overall_status"] if uniform is not None else "unknown",
        reason=uniform["failure_reason"] if uniform is not None else "",
        coverage=uniform["coverage"] if uniform is not None else "",
        statuses=mailer.parse_statuses(uniform) if uniform is not None else {},
        colours=mailer.parse_colours(uniform) if uniform is not None else {},
        attachment=attachment,
        visit_at=now().isoformat(timespec="seconds"),
    )


def queue_daily_mail(row_id: int) -> dict[str, Any]:
    """Queue today's message. Never allowed to disturb a student's attendance."""
    try:
        notice = build_notice(row_id)
        if notice is None:
            return {"queued": False, "reason": "no_record"}
        return MAILER.submit(notice)
    except Exception as exc:  # mail is a convenience, not part of attendance
        log.warning("Could not queue mail for student %s: %s", row_id, exc)
        return {"queued": False, "reason": "error", "detail": str(exc)[:200]}


def process_frame(content: bytes, include_uniform: bool, record: bool,
                  manager: kiosk_session.KioskSessionManager | None = None) -> dict[str, Any]:
    """Blocking: run the whole pipeline for one frame."""
    result = PIPELINE.analyze(content, include_uniform=include_uniform,
                              anchor_row=manager.locked_row() if manager else None)
    raw_faces = result.pop("_raw_faces", [])
    uniform_result = result.pop("_uniform_result", None)
    if not record:
        return result

    matched = [face for face in result["faces"] if face.get("state") == MATCHED]

    # The kiosk streams through a session manager: it holds one student, folds each
    # frame into their verdict and decides when the check is over. A uniform model that
    # is not installed cannot contribute, so that kiosk falls back to one frame = one
    # record, and a preview stream never reaches this code at all.
    modelling = uniform_result is None or uniform_result.model_version != "unavailable"
    if manager is not None and include_uniform and modelling:
        return process_session_frame(result, matched, uniform_result, raw_faces, content, manager)

    if len(matched) != 1:
        # An empty frame is not an event; logging every camera frame would add
        # a database write per frame and grow the log without bound.
        if result["faces"]:
            DATABASE.execute("INSERT INTO recognition_events(result, detail) VALUES (?, ?)",
                             ("unknown", result["message"][:200]))
        return result

    entry = matched[0]
    row_id = entry["match"]["row_id"]
    outcome, message, student = record_attendance(row_id, entry["match"]["similarity"])
    result["attendance"] = {"result": outcome, "message": message, "student": student}
    entry["message"] = message

    if uniform_result is not None:
        annotated = (annotated_frame(content, uniform_result, raw_faces,
                                     student.get("full_name") or "")
                     if DATABASE.setting("uniform_evidence_enabled", "0") == "1" else None)
        store_uniform_result(row_id, uniform_result, annotated)
    audit("attendance-kiosk", "recognition", f"{student.get('student_id', '?')}:{outcome}")
    if outcome == "present" or (outcome == "repeat" and MAILER.every_visit()):
        # The first mark of the day, and - when the Delivery panel mails every visit -
        # every mark after it too. `submit` still decides what counts as a duplicate.
        result["mail"] = queue_daily_mail(row_id)
    return result


def process_session_frame(result: dict[str, Any], matched: list[dict[str, Any]],
                          uniform_result, raw_faces: list, content: bytes,
                          manager: kiosk_session.KioskSessionManager) -> dict[str, Any]:
    """Hand one frame to the kiosk session and attach what it decided."""
    if uniform_result is not None and matched:
        annotated = (annotated_frame(content, uniform_result, raw_faces,
                                     (matched[0].get("match") or {}).get("full_name") or "")
                     if DATABASE.setting("uniform_evidence_enabled", "0") == "1" else None)
    else:
        annotated = None
    payload = manager.update(matched, uniform_result.as_payload() if uniform_result else None,
                             annotated)
    result["session"] = payload
    if payload is None:
        if result["faces"] and not matched:
            DATABASE.execute("INSERT INTO recognition_events(result, detail) VALUES (?, ?)",
                             ("unknown", result["message"][:200]))
        return result

    result["attendance"] = payload.get("attendance") or {}
    entry = next((face for face in matched
                  if (face.get("match") or {}).get("row_id") == payload["student"]["row_id"]), None)
    if entry is not None:
        entry["message"] = result["attendance"].get("message") or ""
    if payload["final"] and payload.get("mail"):
        result["mail"] = payload["mail"]
    return result


@app.post("/api/recognition/recognize")
async def recognize(image: UploadFile = File(...), uniform: bool = Query(default=True),
                    mark: bool = Query(default=True)) -> dict[str, Any]:
    content = await image.read()
    ENGINE.load()
    if not ENGINE.available:
        raise HTTPException(status_code=503, detail=ENGINE.error or "Face engine is not installed.")
    try:
        return await run_in_threadpool(process_frame, content, uniform, mark)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# ------------------------------------------------------------- live websocket
class FrameMailbox:
    """Latest-frame-wins slot so a slow frame is replaced rather than queued.

    Waiting happens on the event loop, never on the inference thread: a thread
    parked in a condition wait would steal capacity from the next frame.
    """

    def __init__(self) -> None:
        self.item: tuple[int, bytes] | None = None
        self.version = 0
        self.event = asyncio.Event()

    def push(self, payload: bytes) -> int:
        self.version += 1
        self.item = (self.version, payload)
        self.event.set()
        return self.version

    async def take(self) -> tuple[int, bytes]:
        while self.item is None:
            await self.event.wait()
            self.event.clear()
        item, self.item = self.item, None
        return item


@app.websocket("/ws/live")
async def live(socket: WebSocket, mode: str = "kiosk") -> None:
    """Stream analysis results for camera frames.

    mode=kiosk   : recognises students and records attendance.
    mode=preview : detection only, used while enrolling so no attendance is written.

    A reconnect does not reset the session: whatever the last student had gathered is
    still worth saving, and the first frame of the new stream closes and files it.
    """
    await socket.accept()
    record = mode != "preview"
    manager = SESSION if record else None
    mailbox = FrameMailbox()
    state = {"uniform": DATABASE.setting("live_uniform_enabled", "1") == "1"}
    loop = asyncio.get_running_loop()

    async def worker() -> None:
        while True:
            version, payload = await mailbox.take()
            try:
                result = await loop.run_in_executor(
                    INFERENCE, process_frame, payload, state["uniform"], record, manager)
                result["frame"] = version
            except Exception:
                # Keep the stream alive on a bad frame, but never forward the
                # exception text: it can contain server paths.
                log.exception("Frame %s failed", version)
                result = {"frame": version, "status": "error", "message": "Could not analyse that frame.",
                          "faces": [], "uniform": {}}
            try:
                await socket.send_json(result)
            except Exception:
                return

    task = asyncio.create_task(worker())
    try:
        while True:
            message = await socket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if message.get("bytes"):
                mailbox.push(message["bytes"])
            elif message.get("text"):
                try:
                    control = json.loads(message["text"])
                except ValueError:
                    continue
                if isinstance(control, dict) and control.get("type") == "config":
                    state["uniform"] = bool(control.get("uniform", state["uniform"]))
                    if manager is not None and not state["uniform"]:
                        # Uniform checking is off, so an open session has nothing left
                        # to gather and the next student should be served immediately.
                        manager.reset()
    except WebSocketDisconnect:
        pass
    finally:
        task.cancel()


# ------------------------------------------------------------------- uniform
@app.get("/api/uniform-records")
def uniform_records(_: dict[str, Any] = Depends(session_admin)) -> list[dict[str, Any]]:
    return [dict(row) for row in DATABASE.all(
        "SELECT u.*, s.student_id, s.full_name, s.department FROM uniform_records u "
        "JOIN students s ON s.id=u.student_id ORDER BY u.event_time DESC LIMIT 1000")]


@app.post("/api/uniform/check")
async def uniform_check(image: UploadFile = File(...), annotate: bool = Query(default=True),
                        _: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    """Run the uniform detector on one frame and return boxes plus an annotated copy."""
    content = await image.read()
    UNIFORM.load()
    if not UNIFORM.available:
        raise HTTPException(status_code=503, detail=UNIFORM.error)

    def run() -> dict[str, Any]:
        # The same face anchor the kiosk uses, so this page grades a person and
        # not whatever uniforms happen to be hanging on the wall behind them.
        anchor = None
        if ENGINE.available:
            _, faces, _, _ = ENGINE.detect_in_bytes(content, embed=False)
            anchor = anchor_face_box(faces)
        result = UNIFORM.detect(content, face_box=anchor)
        payload = result.as_payload()
        if annotate:
            source = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
            canvas = UNIFORM.annotate(source, result)
            ok, buffer = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                payload["annotated_base64"] = "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode()
        return payload

    return await run_in_threadpool(run)


@app.get("/api/export/uniform.xlsx")
def export_uniform_sheet(tz_offset: int = 0, _: dict[str, Any] = Depends(session_admin)) -> StreamingResponse:
    return reports.uniform_report(DATABASE, tz_offset, "xlsx")


@app.get("/api/export/uniform.csv")
def export_uniform(tz_offset: int = 0, _: dict[str, Any] = Depends(session_admin)) -> StreamingResponse:
    return reports.uniform_report(DATABASE, tz_offset, "csv")


@app.get("/evidence/{name}")
def evidence_image(name: str, _: dict[str, Any] = Depends(session_admin)) -> Response:
    """Annotated attendance photos: student images, so not served anonymously."""
    photo = evidence.read(DATABASE, name)
    if photo is None:
        raise HTTPException(status_code=404, detail="Evidence image not found.")
    return Response(content=photo, media_type="image/jpeg")


@app.delete("/api/uniform/evidence")
def delete_uniform_evidence(_: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    """Forget every stored photo; the uniform verdicts they belong to stay."""
    removed = evidence.clear(DATABASE)
    DATABASE.execute("UPDATE uniform_records SET evidence_image_path=NULL")
    audit("admin", "evidence_deleted", f"photos={removed}")
    return {"ok": True, "removed": removed}


# ----------------------------------------------------------------- attendance
@app.get("/api/attendance")
def attendance(_: dict[str, Any] = Depends(session_admin)) -> list[dict[str, Any]]:
    return [dict(row) for row in DATABASE.all(
        "SELECT a.attendance_date, a.first_seen_at, a.confidence, s.student_id, s.full_name, s.department "
        "FROM attendance a JOIN students s ON s.id=a.student_id ORDER BY a.first_seen_at DESC LIMIT 1000")]


@app.delete("/api/attendance/today")
def delete_today_attendance(admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    today = now().date().isoformat()
    removed = DATABASE.modify("DELETE FROM attendance WHERE attendance_date=?", (today,))
    audit(admin["username"], "attendance_deleted_today", f"date={today};removed={removed}")
    return {"ok": True, "date": today, "removed": removed}


@app.get("/api/export/attendance.xlsx")
def export_attendance_sheet(tz_offset: int = 0,
                            _: dict[str, Any] = Depends(session_admin)) -> StreamingResponse:
    return reports.attendance_report(DATABASE, tz_offset, "xlsx")


@app.get("/api/export/attendance.csv")
def export_attendance(tz_offset: int = 0, _: dict[str, Any] = Depends(session_admin)) -> StreamingResponse:
    return reports.attendance_report(DATABASE, tz_offset, "csv")


# ----------------------------------------------------------------------- logs
# One readable stream built from two tables: every attempt the camera made in
# recognition_events and every action taken in audit_logs. A successful mark is
# written to both, and the recognition_events row carries the student and the score,
# so the duplicate 'recognition' action is left out of the stream.
CAMERA_CATEGORY = "attendance"
OTHER_CATEGORY = "system"
AUDIT_CATEGORIES: dict[str, tuple[str, ...]] = {
    "attendance": ("attendance_deleted_today",),
    "students": ("student_created", "student_updated", "student_archived", "student_restored",
                 "student_permanently_deleted", "student_enrolled", "student_accuracy_sample_added"),
    "sign-in": ("login", "login_failed", "password_changed"),
    "data": ("database_created", "database_selected", "database_renaming", "database_renamed",
             "database_imported", "database_added"),
    "settings": ("settings_changed", "uniform_settings_changed", "email_settings_changed",
                 "email_connection_changed"),
    "email": ("email_sent", "email_retried", "email_test"),
}
CATEGORY_OF_ACTION = {entry: name for name, actions in AUDIT_CATEGORIES.items() for entry in actions}
LOGGED_ACTIONS = ("recognition",)  # already in recognition_events, with more detail

_LOG_UNION = """
    SELECT 'camera' AS source, e.id AS id, e.event_time AS at,
           COALESCE(s.student_id, '') AS actor, e.result AS action,
           e.detail AS detail, e.confidence AS confidence
    FROM recognition_events e LEFT JOIN students s ON s.id = e.student_id
    {camera_filter}
    UNION ALL
    SELECT 'admin' AS source, a.id AS id, a.event_time AS at,
           a.actor AS actor, a.action AS action, a.detail AS detail, NULL AS confidence
    FROM audit_logs a
    WHERE a.action NOT IN {logged}
    {admin_filter}
"""


def _placeholders(values: list[str]) -> str:
    return "(" + ", ".join("?" for _ in values) + ")"


def _log_union(camera_filter: str = "", admin_filter: str = "") -> tuple[str, list[Any]]:
    """The two tables as one set of columns, and the parameters its branches need."""
    logged = list(LOGGED_ACTIONS)
    union = _LOG_UNION.format(camera_filter=camera_filter, admin_filter=admin_filter,
                              logged=_placeholders(logged))
    return union, logged


def _like_pattern(text: str) -> str:
    """A contains-search that treats a stray % or _ in the box as an ordinary character."""
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _utc_edge(value: str, tz_offset: int, end_of_day: bool) -> str:
    """A date the operator picked in their own timezone, as the UTC text the log uses.

    tz_offset is what a browser reports as minutes-behind-UTC, so UTC+5:30 sends -330.
    """
    try:
        moment = datetime.fromisoformat(value[:10])
    except ValueError:
        return value[:19]
    if end_of_day:
        moment = moment + timedelta(days=1) - timedelta(seconds=1)
    moment = moment + timedelta(minutes=tz_offset)
    return moment.strftime("%Y-%m-%d %H:%M:%S")


def log_stream(category: str = "", action: str = "", actor: str = "", query: str = "",
               since: str = "", until: str = "", tz_offset: int = 0,
               limit: int = 0, offset: int = 0, count: bool = False) -> tuple[str, list[Any]]:
    """SQL and parameters for the combined log, with or without the page window."""
    tz_offset = max(-840, min(840, tz_offset))

    camera_filter = "" if category in ("", CAMERA_CATEGORY) else "WHERE 0"
    admin_filter = ""
    filters: list[Any] = []
    if category == OTHER_CATEGORY:
        grouped = sorted(CATEGORY_OF_ACTION)
        admin_filter = f"AND a.action NOT IN {_placeholders(grouped)}"
        filters += grouped
    elif category:
        grouped = sorted(name for name, group in CATEGORY_OF_ACTION.items() if group == category)
        if grouped:
            admin_filter = f"AND a.action IN {_placeholders(grouped)}"
            filters += grouped
        else:  # a category with no actions of its own still holds camera rows
            admin_filter = "AND 0"

    clauses: list[str] = []
    where: list[Any] = []
    if action:
        clauses.append("action = ?")
        where.append(action)
    if actor:
        clauses.append("actor = ?")
        where.append(actor)
    if query:
        clauses.append("(detail LIKE ? ESCAPE '\\' OR action LIKE ? ESCAPE '\\' OR actor LIKE ? ESCAPE '\\')")
        pattern = _like_pattern(query)
        where += [pattern, pattern, pattern]
    if since:
        clauses.append("at >= ?")
        where.append(_utc_edge(since, tz_offset, False))
    if until:
        clauses.append("at <= ?")
        where.append(_utc_edge(until, tz_offset, True))

    union, params = _log_union(camera_filter, admin_filter)
    tail = " WHERE " + " AND ".join(clauses) if clauses else ""
    params += filters + where
    if count:
        return f"SELECT COUNT(*) AS n FROM ({union}){tail}", params
    sql = f"SELECT * FROM ({union}){tail} ORDER BY at DESC, id DESC"
    if limit:
        sql += " LIMIT ? OFFSET ?"
        params += [limit, offset]
    return sql, params


def log_filter_notes(category: str, action: str, actor: str, query: str, since: str,
                     until: str) -> tuple[str, ...]:
    """What the exported log was filtered by, so the file explains itself later."""
    parts = []
    if category:
        parts.append(f"category {category}")
    if action:
        parts.append(f"action {reports.words(action).lower()}")
    if actor:
        parts.append(f"who {actor}")
    if query:
        parts.append(f"search '{query}'")
    if since or until:
        # These arrive as the plain dates from the filter bar, so they are printed as typed.
        # Running them through the time zone would shift a day boundary.
        parts.append(f"between {since[:10] or 'the beginning'} and {until[:10] or 'now'}")
    return ("Filtered by " + ", ".join(parts) if parts
            else "No filter applied: every record in this database.",
            "Times are local to the computer that exported this file.")


def log_facets() -> dict[str, Any]:
    """Everything the filter bar can offer: values that actually occur, with counts."""
    union, params = _log_union()
    counts = DATABASE.all(f"SELECT source, action, actor, COUNT(*) AS n FROM ({union}) "
                          "GROUP BY source, action, actor", params)
    actions: dict[str, dict[str, Any]] = {}
    actors: dict[str, int] = {}
    for row in counts:
        category = CAMERA_CATEGORY if row["source"] == "camera" else CATEGORY_OF_ACTION.get(
            row["action"], OTHER_CATEGORY)
        entry = actions.setdefault(row["action"], {"action": row["action"], "category": category, "count": 0})
        entry["count"] += row["n"]
        actors[row["actor"]] = actors.get(row["actor"], 0) + row["n"]
    span = dict(DATABASE.one(f"SELECT MIN(at) AS first_at, MAX(at) AS last_at, COUNT(*) AS total "
                             f"FROM ({union})", params) or {})
    return {"actions": sorted(actions.values(), key=lambda item: (item["category"], -item["count"])),
            "actors": [{"actor": name, "count": count} for name, count in
                       sorted(actors.items(), key=lambda item: -item[1]) if name],
            "categories": [{"category": name, "count": sum(item["count"] for item in actions.values()
                                                            if item["category"] == name)}
                           for name in list(AUDIT_CATEGORIES) + [OTHER_CATEGORY]],
            "first_at": span.get("first_at"), "last_at": span.get("last_at"),
            "total": span.get("total", 0)}


@app.get("/api/audit")
def audit_list(category: str = "", action: str = "", actor: str = "", q: str = "",
               since: str = "", until: str = "", tz_offset: int = 0,
               limit: int = Query(default=60, ge=1, le=500),
               offset: int = Query(default=0, ge=0),
               _: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    sql, params = log_stream(category, action, actor, q.strip(), since, until, tz_offset, limit, offset)
    rows = [dict(row) for row in DATABASE.all(sql, params)]
    counting, count_params = log_stream(category, action, actor, q.strip(), since, until,
                                         tz_offset, count=True)
    total = dict(DATABASE.one(counting, count_params) or {})
    return {"rows": rows, "total": total["n"], "limit": limit, "offset": offset,
            "facets": log_facets()}


def audit_report(category: str, action: str, actor: str, q: str, since: str, until: str,
                 tz_offset: int, fmt: str) -> StreamingResponse:
    """The filtered view as a file, so a screenshot of a page is never the evidence."""
    sql, params = log_stream(category, action, actor, q.strip(), since, until, tz_offset, 20000)
    rows = [dict(row) | {"category": CAMERA_CATEGORY if row["source"] == "camera"
                         else CATEGORY_OF_ACTION.get(row["action"], OTHER_CATEGORY)}
            for row in DATABASE.all(sql, params)]
    return reports.log_report(DATABASE, rows, log_filter_notes(category, action, actor,
                                                               q.strip(), since, until),
                              tz_offset, fmt)


@app.get("/api/export/audit.xlsx")
def export_audit_sheet(category: str = "", action: str = "", actor: str = "", q: str = "",
                       since: str = "", until: str = "", tz_offset: int = 0,
                       _: dict[str, Any] = Depends(session_admin)) -> StreamingResponse:
    return audit_report(category, action, actor, q, since, until, tz_offset, "xlsx")


@app.get("/api/export/audit.csv")
def export_audit(category: str = "", action: str = "", actor: str = "", q: str = "",
                 since: str = "", until: str = "", tz_offset: int = 0,
                 _: dict[str, Any] = Depends(session_admin)) -> StreamingResponse:
    return audit_report(category, action, actor, q, since, until, tz_offset, "csv")


# --------------------------------------------------------------- settings/DB
@app.get("/api/settings")
def get_settings(admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for row in DATABASE.all("SELECT key, value FROM settings"):
        key, value = row["key"], row["value"]
        if key == "recognition_threshold":
            result[key] = float(value)
        elif key.endswith("_enabled"):
            result[key] = value == "1"
        else:
            result[key] = int(value) if value.isdigit() else value
    result["engine"] = config.EMBEDDING_VERSION
    result["threshold_range"] = [config.FACE_MATCH_MIN, config.FACE_MATCH_MAX]
    return result


@app.put("/api/settings")
def update_settings(payload: SettingsRequest, admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    DATABASE.execute("UPDATE settings SET value=? WHERE key='recognition_threshold'", (str(payload.recognition_threshold),))
    DATABASE.execute("UPDATE settings SET value=? WHERE key='session_minutes'", (str(payload.session_minutes),))
    for key, value in (("kiosk_session_seconds", payload.kiosk_session_seconds),
                       ("kiosk_session_hold_seconds", payload.kiosk_session_hold_seconds),
                       ("kiosk_session_reset_seconds", payload.kiosk_session_reset_seconds)):
        if value is not None:
            DATABASE.execute("INSERT INTO settings(key, value) VALUES (?, ?) "
                             "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))
    audit(admin["username"], "settings_changed",
          f"threshold={payload.recognition_threshold} session={payload.kiosk_session_seconds} "
          f"hold={payload.kiosk_session_hold_seconds}")
    return get_settings(admin=admin)


@app.put("/api/uniform/settings")
def update_uniform_settings(payload: UniformSettingsRequest,
                            admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    DATABASE.execute("UPDATE settings SET value=? WHERE key='uniform_evidence_enabled'",
                     ("1" if payload.evidence_enabled else "0",))
    DATABASE.execute("INSERT INTO settings(key, value) VALUES ('live_uniform_enabled', ?) "
                     "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                     ("1" if payload.live_uniform_enabled else "0",))
    audit(admin["username"], "uniform_settings_changed",
          f"evidence={payload.evidence_enabled} live={payload.live_uniform_enabled}")
    return payload.model_dump()


# ------------------------------------------------------------------------ email
@app.get("/api/email")
def email_state(_: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    return {"status": MAILER.status(), "outbox": MAILER.outbox()}


@app.put("/api/email/settings")
def update_email_settings(payload: EmailSettingsRequest,
                          admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    values = [("email_enabled", "1" if payload.enabled else "0"),
              ("email_attach_evidence", "1" if payload.attach_evidence else "0")]
    if payload.frequency:
        values.append(("email_frequency", payload.frequency))
    for key, value in values:
        DATABASE.execute("INSERT INTO settings(key, value) VALUES (?, ?) "
                         "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))
    audit(admin["username"], "email_settings_changed",
          f"enabled={payload.enabled} evidence={payload.attach_evidence} "
          f"frequency={payload.frequency or MAILER.frequency()}")
    if payload.enabled:
        MAILER.request_send()  # anything written while it was off goes now
    return {"status": MAILER.status()}


@app.put("/api/email/connection")
def update_email_connection(payload: EmailConnectionRequest,
                            admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    """Store the SMTP form in this database and switch the mailer over to it."""
    mailer.save_settings(DATABASE, {
        "SMTP_HOST": payload.smtp_host,
        "SMTP_PORT": str(payload.smtp_port),
        "SMTP_SECURITY": "starttls" if payload.use_starttls else "ssl",
        "SMTP_USERNAME": payload.smtp_user,
        "EMAIL_FROM": payload.email_from,
        "SMTP_PASSWORD": payload.smtp_password,
    })
    MAILER.sync()
    audit(admin["username"], "email_connection_changed",
          f"{payload.smtp_host}:{payload.smtp_port} as "
          f"{payload.email_from or payload.smtp_user or '-'} "
          f"{'password updated' if payload.smtp_password else 'password unchanged'}")
    return {"status": MAILER.status()}


@app.post("/api/email/test")
def email_test(payload: EmailTestRequest, admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    """Send one fully laid-out example, without touching the outbox."""
    report = MAILER.send_now(mailer.sample_notice(payload.address, admin["username"]))
    audit(admin["username"], "email_test", f"{payload.address}:{'sent' if report['ok'] else report['error'][:120]}")
    if not report["ok"]:
        # A refused sign-in carries its own remedy; the operator needs to read it here
        # rather than being handed a socket error and a search engine.
        detail = report["error"] + (f" {report['hint']}" if report.get("hint") else "")
        raise HTTPException(status_code=502, detail=detail[:900])
    return report


@app.post("/api/email/send")
def email_send(payload: EmailSendRequest, admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    """Queue (or re-queue) the message for one student for one day."""
    notice = build_notice(payload.student_pk, payload.date or None)
    if notice is None:
        raise HTTPException(status_code=404, detail="No attendance or uniform record for that student and day.")
    report = MAILER.submit(notice, force=True)
    audit(admin["username"], "email_sent", f"{notice.student_id}:{payload.date or 'today'}:"
          f"{'queued' if report.get('queued') else report.get('reason', '?')}")
    if not report.get("queued"):
        raise HTTPException(status_code=400, detail=report.get("detail") or report.get("reason", "not queued"))
    return report


@app.post("/api/email/outbox/{message_id}/retry")
def email_retry(message_id: int, admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    changed = MAILER.retry(message_id)
    audit(admin["username"], "email_retried", str(message_id))
    if not changed:
        raise HTTPException(status_code=409, detail="That message is not in a retryable state.")
    return {"ok": True, "id": message_id}


@app.post("/api/email/flush")
def email_flush(_: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    """Drain the queue on demand, so the dashboard can report a verdict at once."""
    # The panel's button says *everything queued*, so it does not wait out a back-off.
    return MAILER.flush(force=True)


def database_files() -> list[Path]:
    return sorted(data_dir().glob("*.db"), key=lambda path: path.name.lower())


def size_display(size: int) -> str:
    if size >= 1024 ** 3:
        return f"{size / (1024 ** 3):.2f} GB"
    if size >= 1024 ** 2:
        return f"{size / (1024 ** 2):.2f} MB"
    return f"{size / 1024:.1f} KB"


@app.get("/api/data/databases/public")
def list_databases_public() -> dict[str, Any]:
    """Filenames only, so the login page can offer a database picker before sign-in."""
    return {"active": DATABASE.path.name,
            "files": [{"name": path.stem, "filename": path.name} for path in database_files()]}


# A database can also be started or added from the login page. Losing the password of the
# one that is open locks an operator out of that file, not out of the system: they can
# create an empty one, or bring back a previous one whose password they still know.
DATABASES_KEPT = 40


@app.post("/api/auth/databases")
def create_database_public(payload: DatabaseRequest) -> dict[str, Any]:
    """Make an empty database, open it, and hand back the password it was created with."""
    if len(list(database_files())) >= DATABASES_KEPT:
        raise HTTPException(status_code=422,
                            detail=f"This folder already holds {DATABASES_KEPT} databases. "
                                   "Delete one you no longer need, then try again.")
    target = data_dir() / f"{payload.name}.db"
    if target.exists():
        raise HTTPException(status_code=409, detail="A database with that name already exists.")
    switch_database(target)
    password = ensure_default_admin()
    audit("admin", "database_created", f"{target.name} from the login page")
    return {"ok": True, "name": payload.name, "active": target.name, "password": password}


@app.post("/api/auth/databases/import")
async def import_database_public(file: UploadFile = File(...)) -> dict[str, Any]:
    """Add a forwarded database to the folder without opening it.

    Signing in is still the gate: the file's own administrator password has to verify on
    this page, so a database dropped here exposes nothing and changes nothing on its own.
    """
    target, size = await receive_database(file)
    audit("admin", "database_added", f"{target.name} from the login page; bytes={size}")
    return {"ok": True, "name": target.stem, "filename": target.name,
            "size_display": size_display(size)}


@app.get("/api/data/databases")
def list_databases(_: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    return {"folder": str(data_dir()), "active": DATABASE.path.name,
            "files": [{"name": path.stem, "filename": path.name, "size": path.stat().st_size,
                       "size_display": size_display(path.stat().st_size)} for path in database_files()]}


def switch_database(target: Path) -> None:
    global DATABASE
    DATABASE = Database(target)
    PIPELINE.database = DATABASE
    PIPELINE.gallery = Gallery(DATABASE)
    remember_database(target)
    # Each database carries its own mail settings, so the live ones change here.
    MAILER.sync()
    # Row ids only mean something inside the database that issued them.
    SESSION.reset()


@app.post("/api/data/databases")
def create_database(payload: DatabaseRequest, admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    target = data_dir() / f"{payload.name}.db"
    if target.exists():
        raise HTTPException(status_code=409, detail="A database with that name already exists.")
    switch_database(target)
    ensure_default_admin()
    audit(admin["username"], "database_created", target.name)
    return {"ok": True, "active": target.name}


# Tables a file has to hold before this kiosk will call it one of its own databases.
# The rest are created by Database() when it opens, so an older export still loads.
DATABASE_TABLES = ("admins", "students", "attendance", "uniform_records")
IMPORT_CHUNK = 1024 * 1024
IMPORT_LIMIT = 512 * 1024 * 1024  # a whole college year of records stays far under this


def imported_name(filename: str) -> str:
    """The name a shared file arrives with, made safe for the data folder.

    A database forwarded over WhatsApp or e-mail keeps its display name, spaces,
    brackets and the sender's folders included, so anything outside letters, numbers,
    hyphens and underscores becomes a hyphen.
    """
    stem = Path(str(filename or "")).name
    if stem.lower().endswith(".db"):
        stem = stem[:-3]
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", stem).strip("-.")[:64]
    try:
        return DatabaseRequest(name=cleaned).name
    except ValidationError:
        raise HTTPException(status_code=422,
                            detail="That file name cannot be used for a database. Rename the file and try again.")


def discard(path: Path) -> None:
    """Delete an upload, plus any write-ahead sidecars SQLite made while checking it."""
    for suffix in ("", "-wal", "-shm"):
        Path(str(path) + suffix).unlink(missing_ok=True)


def save_upload(file: UploadFile, destination: Path) -> int:
    """Write an upload straight to disk, in chunks, refusing anything too large."""
    written = 0
    with destination.open("wb") as handle:
        while chunk := file.file.read(IMPORT_CHUNK):
            written += len(chunk)
            if written > IMPORT_LIMIT:
                raise HTTPException(status_code=413,
                                    detail=f"That file is bigger than {IMPORT_LIMIT // 2**20} MB "
                                           "and cannot be a database of this size.")
            handle.write(chunk)
    return written


def inspect_database(path: Path) -> None:
    """Prove the file is a database this kiosk can read, before it becomes the live one.

    Somebody else's .db, a half-downloaded attachment and a renamed zip all arrive here,
    and opening one of those as the active database would look like a corrupted system.
    """
    with path.open("rb") as handle:
        magic = handle.read(16)
    if magic != b"SQLite format 3\x00":
        raise HTTPException(status_code=422,
                            detail="That file is not a database made by this system.")
    try:
        connection = sqlite3.connect(f"file:{quote(path.as_posix(), safe='/:')}?mode=ro", uri=True)
    except sqlite3.Error:
        raise HTTPException(status_code=422, detail="That database could not be opened.")
    try:
        verdict = connection.execute("PRAGMA integrity_check").fetchone()[0]
        tables = {row[0] for row in
                  connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    except sqlite3.Error:
        raise HTTPException(status_code=422,
                            detail="That database is damaged and could not be read.")
    finally:
        connection.close()
    if verdict != "ok":
        raise HTTPException(status_code=422,
                            detail=f"That database fails its own check ({verdict}).")
    missing = [name for name in DATABASE_TABLES if name not in tables]
    if missing:
        raise HTTPException(status_code=422,
                            detail="That is a SQLite file, but not a records database - "
                                   f"it has no {', '.join(missing)} table.")


async def receive_database(file: UploadFile) -> tuple[Path, int]:
    """Write an uploaded database into the data folder under a safe name, checked first.

    Somebody else's .db, a half-downloaded attachment and a renamed zip all arrive here,
    and opening one of those as the live database would look like a corrupted system.
    """
    name = imported_name(file.filename)
    target = data_dir() / f"{name}.db"
    if target.exists():
        raise HTTPException(status_code=409,
                            detail=f"A database called {name} is already in the folder. "
                                   "Rename the file, or choose another.")
    staging = data_dir() / f".importing-{secrets.token_hex(6)}.db"
    try:
        size = await run_in_threadpool(save_upload, file, staging)
        await run_in_threadpool(inspect_database, staging)
        staging.replace(target)
    except Exception:
        discard(staging)
        raise
    # Opening a WAL database for its check leaves a -wal and -shm of their own beside it,
    # named after the staging file that no longer exists. They are empty by construction -
    # the upload was a single file - but a stray ".importing-*.db-wal" in this folder is
    # noise nobody can explain later.
    discard(staging)
    return target, size


@app.post("/api/data/databases/import")
async def import_database(file: UploadFile = File(...),
                          admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    """Add a database that came from elsewhere - forwarded, mailed, copied from another
    laptop - and open it, so its records appear in the console at once."""
    target, size = await receive_database(file)
    switch_database(target)
    ensure_default_admin()
    audit(admin["username"], "database_imported",
          f"file={Path(str(file.filename or '')).name}; bytes={size}")
    return {"ok": True, "active": target.name, "name": target.stem, "size": size,
            "size_display": size_display(size)}


@app.post("/api/data/databases/select")
def select_database(payload: DatabaseRequest, admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    target = data_dir() / f"{payload.name}.db"
    if not target.exists():
        raise HTTPException(status_code=404, detail="Database file not found in the data folder.")
    switch_database(target)
    ensure_default_admin()
    audit(admin["username"], "database_selected", target.name)
    return {"ok": True, "active": target.name}


@app.post("/api/data/databases/rename")
def rename_database(payload: DatabaseRequest, admin: dict[str, Any] = Depends(session_admin)) -> dict[str, Any]:
    current = DATABASE.path
    target = data_dir() / f"{payload.name}.db"
    if current.resolve() == target.resolve():
        raise HTTPException(status_code=400, detail="Choose a different database name.")
    if target.exists():
        raise HTTPException(status_code=409, detail="A database with that name already exists.")
    audit(admin["username"], "database_renaming", f"{current.name} -> {target.name}")
    # Flush the write-ahead log first: moving the main file while uncommitted
    # pages sit in a -wal beside it would silently drop the newest rows.
    with DATABASE.connection() as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    for suffix in ("", "-wal", "-shm"):
        source = Path(str(current) + suffix)
        if source.exists():
            shutil.move(str(source), str(target) + suffix)
    switch_database(target)
    audit(admin["username"], "database_renamed", target.name)
    return {"ok": True, "active": target.name}


@app.get("/api/data/backup")
def backup_database(_: dict[str, Any] = Depends(session_admin)) -> FileResponse:
    stamp = now().strftime("%Y%m%dT%H%M%S")
    config.BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
    backup = config.BACKUPS_DIR / f"{DATABASE.path.stem}_{stamp}.db"
    with DATABASE.connection() as source, sqlite3.connect(backup) as destination:
        source.backup(destination)
    # Downloading the backup button repeatedly would otherwise pile up files.
    kept = sorted(config.BACKUPS_DIR.glob("*.db"), key=lambda path: path.stat().st_mtime, reverse=True)
    for old in kept[BACKUP_KEEP:]:
        old.unlink(missing_ok=True)
    return FileResponse(backup, filename=backup.name, media_type="application/octet-stream")

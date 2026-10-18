from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from cryptography.fernet import Fernet, InvalidToken

from . import config

DEFAULT_DB = config.DATABASES_DIR / "attendance.db"
ENCRYPTION_KEY = config.ENCRYPTION_KEY_FILE

SCHEMA = """
CREATE TABLE IF NOT EXISTS admins (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    admin_id INTEGER NOT NULL REFERENCES admins(id) ON DELETE CASCADE,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    department TEXT NOT NULL DEFAULT '',
    email TEXT NOT NULL DEFAULT '',
    embedding_json TEXT,
    enrollment_samples_json TEXT,
    accuracy_samples_json TEXT,
    pose_count INTEGER NOT NULL DEFAULT 0,
    embedding_version TEXT,
    enrolled_at TEXT,
    updated_at TEXT,
    active INTEGER NOT NULL DEFAULT 1,
    archived_at TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    attendance_date TEXT NOT NULL,
    first_seen_at TEXT NOT NULL,
    confidence REAL NOT NULL,
    UNIQUE(student_id, attendance_date)
);

CREATE TABLE IF NOT EXISTS recognition_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_time TEXT NOT NULL DEFAULT (datetime('now')),
    result TEXT NOT NULL,
    student_id INTEGER REFERENCES students(id) ON DELETE SET NULL,
    confidence REAL,
    detail TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS uniform_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_time TEXT NOT NULL DEFAULT (datetime('now')),
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    uniform_shirt_status TEXT NOT NULL,
    uniform_pants_status TEXT NOT NULL,
    black_shoes_status TEXT NOT NULL,
    tie_status TEXT NOT NULL,
    college_logo_badge_status TEXT NOT NULL,
    department_year_badge_status TEXT NOT NULL,
    overall_status TEXT NOT NULL,
    failure_reason TEXT NOT NULL DEFAULT '',
    confidence_json TEXT NOT NULL DEFAULT '{}',
    colour_json TEXT NOT NULL DEFAULT '{}',
    evidence_image_path TEXT,
    model_version TEXT NOT NULL DEFAULT 'unavailable',
    coverage TEXT NOT NULL DEFAULT 'unknown'
);

CREATE TABLE IF NOT EXISTS evidence_images (
    name TEXT PRIMARY KEY,
    student_id INTEGER REFERENCES students(id) ON DELETE CASCADE,
    image BLOB NOT NULL,
    bytes INTEGER NOT NULL DEFAULT 0,
    saved_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_time TEXT NOT NULL DEFAULT (datetime('now')),
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS emails (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    purpose TEXT NOT NULL DEFAULT 'daily_attendance',
    student_id INTEGER REFERENCES students(id) ON DELETE CASCADE,
    send_date TEXT NOT NULL,
    to_address TEXT NOT NULL,
    subject TEXT NOT NULL,
    body_text TEXT NOT NULL,
    body_html TEXT NOT NULL,
    attachment_path TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT NOT NULL DEFAULT '',
    queued_at TEXT NOT NULL DEFAULT (datetime('now')),
    next_attempt_at TEXT NOT NULL DEFAULT (datetime('now')),
    sent_at TEXT,
    UNIQUE(student_id, send_date, purpose)
);

CREATE INDEX IF NOT EXISTS idx_sessions_expires ON sessions(expires_at);
CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(attendance_date);
CREATE INDEX IF NOT EXISTS idx_recognition_time ON recognition_events(event_time);
CREATE INDEX IF NOT EXISTS idx_audit_time ON audit_logs(event_time);
CREATE INDEX IF NOT EXISTS idx_emails_queue ON emails(status, next_attempt_at);
"""

DEFAULT_SETTINGS = {
    "recognition_threshold": str(config.FACE_MATCH_THRESHOLD),
    "session_minutes": "60",
    "uniform_evidence_enabled": "0",
    "live_uniform_enabled": "1",
    # The kiosk holds one student at a time while their uniform is judged across
    # frames: how long a session may run, how long the lock survives an empty frame,
    # and how long the finished card stays up before the next student.
    "kiosk_session_seconds": str(int(config.KIOSK_SESSION_SECONDS)),
    "kiosk_session_hold_seconds": str(int(config.KIOSK_SESSION_HOLD_SECONDS)),
    "kiosk_session_reset_seconds": str(int(config.KIOSK_SESSION_RESET_SECONDS)),
    # Sending stays off until an administrator turns it on, so a machine that
    # happens to have SMTP credentials in its environment cannot start mailing
    # students before anyone has read a sample of the output.
    "email_enabled": "0",
    "email_attach_evidence": "1",
    "email_frequency": config.EMAIL_FREQUENCY,
}


class Database:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or os.getenv("FACE_DB_PATH", DEFAULT_DB))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=15, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 15000")
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connection() as db:
            try:
                db.execute("PRAGMA journal_mode = WAL")
                db.execute("PRAGMA synchronous = NORMAL")
            except sqlite3.OperationalError:
                pass
            db.executescript(SCHEMA)
            for key, value in DEFAULT_SETTINGS.items():
                db.execute("INSERT OR IGNORE INTO settings(key, value) VALUES (?, ?)", (key, value))

            self._migrate(db)
            # Re-encrypting probes every stored vector with Fernet, so it runs
            # once per database rather than on each open or database switch.
            if db.execute("SELECT 1 FROM settings WHERE key='biometrics_encrypted'").fetchone() is None:
                self._encrypt_legacy_biometrics(db)
                db.execute("INSERT INTO settings(key, value) VALUES ('biometrics_encrypted', '1')")

        # One row per student per day, enforced by an index; clean up any
        # duplicates left over from an older schema before creating it.
        with self.connection() as db:
            db.execute(
                "DELETE FROM uniform_records WHERE id NOT IN ("
                "SELECT MAX(id) FROM uniform_records GROUP BY student_id, date(event_time))"
            )
            db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_uniform_records_student_day "
                "ON uniform_records(student_id, date(event_time))"
            )
            db.execute("DELETE FROM sessions WHERE expires_at <= ?",
                       (datetime.now(timezone.utc).replace(microsecond=0).isoformat(),))
            db.execute("DELETE FROM recognition_events WHERE event_time < datetime('now', ?)",
                       (f"-{config.EVIDENCE_RETENTION_DAYS} days",))

    @staticmethod
    def _migrate(db: sqlite3.Connection) -> None:
        columns = {row[1] for row in db.execute("PRAGMA table_info(students)").fetchall()}
        added = []
        for name, definition in (
            ("archived_at", "TEXT"),
            ("accuracy_samples_json", "TEXT"),
            ("pose_count", "INTEGER NOT NULL DEFAULT 0"),
            ("embedding_version", "TEXT"),
            ("updated_at", "TEXT"),
        ):
            if name not in columns:
                db.execute(f"ALTER TABLE students ADD COLUMN {name} {definition}")
                added.append(name)

        uniform_columns = {row[1] for row in db.execute("PRAGMA table_info(uniform_records)").fetchall()}
        if "coverage" not in uniform_columns:
            db.execute("ALTER TABLE uniform_records ADD COLUMN coverage TEXT NOT NULL DEFAULT 'unknown'")
        if "colour_json" not in uniform_columns:
            db.execute("ALTER TABLE uniform_records ADD COLUMN colour_json TEXT NOT NULL DEFAULT '{}'")

        # The 0.35-0.70 range was a dlib *distance* setting. Cosine similarity uses
        # the same numeric band but means the opposite, so recompute from default.
        row = db.execute("SELECT value FROM settings WHERE key='recognition_threshold'").fetchone()
        if row is not None:
            try:
                value = float(row[0])
            except (TypeError, ValueError):
                value = config.FACE_MATCH_THRESHOLD
            if value < config.FACE_MATCH_MIN or value > config.FACE_MATCH_MAX:
                value = config.FACE_MATCH_THRESHOLD
            db.execute("UPDATE settings SET value=? WHERE key='recognition_threshold'", (str(round(value, 3)),))

        # Rows that predate the columns hold dlib vectors and have no pose count.
        # Backfilling means decrypting every student, so it runs only on the
        # startup that actually adds the columns.
        if "pose_count" in added or "embedding_version" in added:
            for student_pk, samples in db.execute(
                "SELECT id, enrollment_samples_json FROM students"
            ).fetchall():
                try:
                    decoded = json.loads(Database.decrypt_text(samples) or "{}")
                    count = len(decoded) if isinstance(decoded, dict) else 0
                except (TypeError, ValueError, InvalidToken):
                    count = 0
                db.execute(
                    "UPDATE students SET pose_count=?, embedding_version=COALESCE(embedding_version, ?) WHERE id=?",
                    (count, config.LEGACY_EMBEDDING_VERSION, student_pk),
                )

    @staticmethod
    def _encryption() -> Fernet:
        ENCRYPTION_KEY.parent.mkdir(parents=True, exist_ok=True)
        if not ENCRYPTION_KEY.exists():
            ENCRYPTION_KEY.write_bytes(Fernet.generate_key())
        return Fernet(ENCRYPTION_KEY.read_bytes())

    @staticmethod
    def _encryption_key_path() -> Path:
        return ENCRYPTION_KEY

    @staticmethod
    def _encrypt_legacy_biometrics(db: sqlite3.Connection) -> None:
        cipher = Database._encryption()
        for row in db.execute("SELECT id, embedding_json, enrollment_samples_json, accuracy_samples_json FROM students").fetchall():
            updates: dict[str, str] = {}
            for field in ("embedding_json", "enrollment_samples_json", "accuracy_samples_json"):
                value = row[field]
                if not value:
                    continue
                try:
                    cipher.decrypt(value.encode("ascii"))
                except (InvalidToken, ValueError, UnicodeError):
                    updates[field] = cipher.encrypt(value.encode("utf-8")).decode("ascii")
            if updates:
                assignments = ", ".join(f"{field}=?" for field in updates)
                db.execute(f"UPDATE students SET {assignments} WHERE id=?", (*updates.values(), row["id"]))

    @classmethod
    def encrypt_text(cls, value: str) -> str:
        return cls._encryption().encrypt(value.encode("utf-8")).decode("ascii")

    @classmethod
    def decrypt_text(cls, value: str | None) -> str | None:
        if not value:
            return value
        try:
            return cls._encryption().decrypt(value.encode("ascii")).decode("utf-8")
        except (InvalidToken, ValueError, UnicodeError):
            return value

    @classmethod
    def encrypt_bytes(cls, value: bytes) -> bytes:
        """A whole image as one Fernet token, for a BLOB column.

        Text and bytes are kept apart on purpose: decrypt_text() hands ciphertext back
        when the key is not the one that wrote it, which is what lets an old row still
        be read, but a photo has to be either a photo or nothing.
        """
        return cls._encryption().encrypt(value)

    @classmethod
    def decrypt_bytes(cls, value: bytes | memoryview | None) -> bytes | None:
        """The stored token opened again, or None when it cannot be opened."""
        if not value:
            return None
        try:
            return cls._encryption().decrypt(bytes(value))
        except (InvalidToken, ValueError, TypeError):
            return None

    def one(self, query: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        with self.connection() as db:
            return db.execute(query, params).fetchone()

    def all(self, query: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self.connection() as db:
            return db.execute(query, params).fetchall()

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> int:
        with self.connection() as db:
            cursor = db.execute(query, params)
            return int(cursor.lastrowid or 0)

    def modify(self, query: str, params: tuple[Any, ...] = ()) -> int:
        """Run a write and return the number of affected rows."""
        with self.connection() as db:
            return int(db.execute(query, params).rowcount)

    def setting(self, key: str, default: str = "") -> str:
        row = self.one("SELECT value FROM settings WHERE key=?", (key,))
        return row["value"] if row else default

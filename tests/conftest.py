"""Shared test fixtures.

The application binds its database, engines and pipeline at import time, so the
environment points at a throw-away database before `app.main` is imported.
Warm-up is disabled and the `pipeline` fixture replaces the engines with fakes,
which keeps the suite fast and deterministic. scripts/smoke_test.py covers the
real YuNet, ArcFace and YOLO path.
"""

from __future__ import annotations

import io
import json
import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TMP = Path(tempfile.mkdtemp(prefix="frs-tests-"))
os.environ["FACE_DB_PATH"] = str(TMP / "test.db")
os.environ["FRS_ADMIN_PASSWORD"] = "Test-Password-2026"
os.environ["FRS_SKIP_WARMUP"] = "1"

from app import config  # noqa: E402
from app.face_engine import Face  # noqa: E402
from app.main import DATABASE, app  # noqa: E402
from app.pipeline import Pipeline  # noqa: E402
from app.security import hash_password  # noqa: E402
from app.uniform import (
    COLOUR_RULES,
    UNIFORM_CLASSES,
    Detection,
    UniformResult,
    _coverage,
    _status,
    check_colour,
    read_colour,
)  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

PASSWORD = "Test-Password-2026"
TABLES = ("sessions", "attendance", "recognition_events", "uniform_records", "audit_logs", "students",
          "admins", "emails")

# A box large enough that read_colour() still has pixels left after its inset.
SHIRT_BOX = (100, 100, 300, 300)

SWATCHES = {
    "blue": (230, 120, 30),
    "black": (28, 28, 28),
    "red": (40, 40, 200),
    "yellow": (40, 200, 230),
    "white": (235, 235, 235),
}


def colour_patch(colour: str, box: tuple[int, int, int, int] = SHIRT_BOX) -> np.ndarray:
    """A fake frame whose box is filled with one flat fabric colour."""
    image = np.full((400, 400, 3), (90, 90, 90), dtype=np.uint8)
    x1, y1, x2, y2 = box
    image[y1:y2, x1:x2] = SWATCHES[colour]
    return image


def vector(seed: int) -> list[float]:
    """A repeatable unit embedding with the 512 dimensions ArcFace produces.

    The standard library generator is used because Windows Application Control
    can block numpy's random extension module (`_sfc64.pyd`) on locked-down
    machines, while the rest of numpy stays usable.
    """
    rng = random.Random(seed)
    values = np.asarray([rng.gauss(0.0, 1.0) for _ in range(config.EMBEDDING_DIM)], dtype=np.float32)
    return [round(float(value), 6) for value in values / np.linalg.norm(values)]


def noise(seed: int, scale: float) -> np.ndarray:
    """A deterministic Gaussian perturbation, for near-duplicate embedding tests."""
    rng = random.Random(seed)
    return np.asarray([rng.gauss(0.0, scale) for _ in range(config.EMBEDDING_DIM)], dtype=np.float32)


def face(box=(200, 100, 320, 300), seed=1, score=0.95, quality=0.6) -> Face:
    return Face(box, score, np.asarray(vector(seed), dtype=np.float32), quality)


def jpeg(tone: int = 0) -> io.BytesIO:
    """A tiny valid JPEG so uploads behave like real camera frames."""
    import cv2

    canvas = np.full((480, 640, 3), tone, dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", canvas)
    assert ok
    return io.BytesIO(buffer.tobytes())


def reset_database() -> None:
    from app.main import LOGIN_ATTEMPTS, SESSION

    LOGIN_ATTEMPTS.clear()  # the brute-force guard must not leak between tests
    SESSION.reset()  # neither may a half-finished kiosk session
    with DATABASE.connection() as conn:
        for table in TABLES:
            conn.execute(f"DELETE FROM {table}")
        conn.execute("INSERT INTO admins(id, username, password_hash) VALUES (1, 'admin', ?)",
                     (hash_password(PASSWORD),))
        conn.execute("UPDATE settings SET value='0' WHERE key='uniform_evidence_enabled'")
        conn.execute("UPDATE settings SET value='0.50' WHERE key='recognition_threshold'")
        conn.execute("UPDATE settings SET value='1' WHERE key='live_uniform_enabled'")
        # The kiosk must not mail anyone while the suite runs.
        conn.execute("UPDATE settings SET value='0' WHERE key='email_enabled'")
        conn.execute("UPDATE settings SET value='1' WHERE key='email_attach_evidence'")
        # ...and how often a student is mailed is a per-test choice, not a leak.
        conn.execute("UPDATE settings SET value='daily' WHERE key='email_frequency'")
        # Mail credentials saved by one test must never be live for the next one.
        conn.execute("DELETE FROM settings WHERE key IN "
                     "('smtp_host', 'smtp_port', 'smtp_security', 'smtp_user', "
                     "'smtp_password', 'email_from')")


class FakeEngine:
    """Stands in for YuNet + ArcFace so analysis behaviour can be tested exactly."""

    def __init__(self, detected: list[Face] | None = None, error: str = ""):
        self.detected = detected
        self.error = error
        self.size = (640, 480)

    @property
    def available(self) -> bool:
        return self.error == ""

    def load(self) -> None:
        return None

    def warmup(self) -> None:
        return None

    def detect_in_bytes(self, content: bytes, embed: bool = True):
        from app.face_engine import _decode

        _decode(content)  # behaves like the real engine on corrupt frames
        faces = self.detected if self.detected is not None else [face()]
        if not embed:
            faces = [Face(item.box, item.score, None, item.quality) for item in faces]
        return None, faces, self.size[0], self.size[1]

    def encode_single_face(self, content: bytes) -> np.ndarray:
        from app.face_engine import _decode

        _decode(content)
        faces = self.detected if self.detected is not None else [face()]
        if not faces:
            raise ValueError("No single face was detected. Frame the face and try again.")
        if len(faces) > 1:
            raise ValueError("More than one face detected. Only one person is allowed.")
        return faces[0].embedding


class FakeUniform:
    # Boxes big enough for read_colour() to have pixels left after its inset.
    BOXES = {"uniform_shirt": (10, 10, 300, 240), "uniform_pants": (10, 250, 300, 430),
             "black_shoes": (10, 440, 300, 470), "tie": (140, 60, 190, 220),
             "college_logo_badge": (40, 60, 90, 110), "department_year_badge": (95, 60, 140, 110)}

    def __init__(self, available: bool = False, wrong_colour: bool = False,
                 items: tuple[str, ...] = ("uniform_shirt", "uniform_pants")):
        self.available = available
        self.wrong_colour = wrong_colour
        # Which garments this fake reports - set it between frames to simulate a
        # camera that sees the shirt now and the trousers later.
        self.items = items
        self.error = "" if available else "Uniform model is not installed."
        self.load_calls = 0
        self.face_box = None

    @property
    def model_version(self) -> str:
        return "fake_model.pt" if self.available else "unavailable"

    def load(self) -> None:
        self.load_calls += 1

    def warmup(self) -> None:
        return None

    def detect(self, content: bytes, face_box=None) -> UniformResult:
        self.face_box = tuple(face_box) if face_box else None
        if not self.available:
            return UniformResult(failure_reason="model_unavailable")
        scores = {"uniform_shirt": 0.82, "uniform_pants": 0.71}
        detections = [Detection(name, self.BOXES[name], scores.get(name, 0.8)) for name in self.items]
        if self.wrong_colour and detections:
            reading = read_colour(colour_patch("black"), detections[0].box)
            detections[0].colour = reading
            detections[0].colour_ok = check_colour(COLOUR_RULES[detections[0].name], reading)
        worn = {item.name: item for item in detections}
        return UniformResult(
            statuses={name: _status(name, worn) for name in UNIFORM_CLASSES},
            confidence={d.name: d.score for d in detections},
            detections=detections,
            model_version=self.model_version,
            coverage=_coverage(worn, 480),
            image_size=(640, 480),
        )

    def annotate(self, image, result):
        return image


@pytest.fixture
def client():
    reset_database()
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def admin(client):
    response = client.post("/api/auth/login", json={"username": "admin", "password": PASSWORD})
    assert response.status_code == 200
    return client


@pytest.fixture
def student(admin):
    response = admin.post("/api/students", json={"student_id": "CSE-001", "full_name": "Ada Lovelace",
                                                 "department": "Computer Science", "email": "ada@college.edu"})
    assert response.status_code == 200
    return response.json()["id"]


@pytest.fixture
def enrolled_student(admin, student):
    """A student with a complete, current-engine gallery entry."""
    poses = ("center", "left", "right", "up", "down")
    samples = {pose: vector(index + 1) for index, pose in enumerate(poses)}
    DATABASE.execute(
        "UPDATE students SET embedding_json=?, enrollment_samples_json=?, pose_count=5, "
        "embedding_version=?, enrolled_at=datetime('now') WHERE id=?",
        (DATABASE.encrypt_text(json.dumps(list(samples.values()))),
         DATABASE.encrypt_text(json.dumps(samples)),
         config.EMBEDDING_VERSION, student),
    )
    from app.main import PIPELINE

    PIPELINE.gallery.invalidate()
    return student


@pytest.fixture
def pipeline(monkeypatch):
    """Point the application at fake engines for the duration of a test."""
    from app import main

    engine, uniform = FakeEngine(), FakeUniform(available=True)
    fake = Pipeline(engine, uniform, main.DATABASE)
    monkeypatch.setattr(main, "PIPELINE", fake)
    monkeypatch.setattr(main, "ENGINE", engine)
    monkeypatch.setattr(main, "UNIFORM", uniform)
    return fake

from __future__ import annotations

import os
from pathlib import Path

# Keep every generated artifact inside the project: Ultralytics otherwise writes
# its settings, font cache and run outputs into the user profile.
os.environ.setdefault("ULTRALYTICS_SETTINGS_DIR", str(Path(__file__).resolve().parent.parent / ".ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "true")

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent

# Model weights - versioned by name, never written by the application.
MODELS_DIR = BASE_DIR / "models"
FACE_MODELS_DIR = MODELS_DIR / "face"
UNIFORM_MODELS_DIR = MODELS_DIR / "uniform"
UNIFORM_CANDIDATES_DIR = UNIFORM_MODELS_DIR / "candidates"
LEGACY_UNIFORM_MODELS_DIR = UNIFORM_MODELS_DIR / "legacy"
PRETRAINED_MODELS_DIR = MODELS_DIR / "pretrained"

# Everything the running system produces or edits.
DATA_DIR = BASE_DIR / "data"
DATABASES_DIR = DATA_DIR / "databases"
BACKUPS_DIR = DATA_DIR / "backups"
ARCHIVES_DIR = DATA_DIR / "archives"
EVIDENCE_DIR = DATA_DIR / "evidence"
KEYS_DIR = DATA_DIR / "keys"

# Training inputs: the labelled YOLO split plus the raw photos it came from.
DATASETS_DIR = BASE_DIR / "datasets"
UNIFORM_DATASET_DIR = DATASETS_DIR / "uniform"
UNIFORM_DATASET_YAML = UNIFORM_DATASET_DIR / "data.yaml"

STATIC_DIR = BASE_DIR / "static"
ACTIVE_DATABASE_FILE = DATABASES_DIR / "active_database.json"
ENCRYPTION_KEY_FILE = Path(os.getenv("FRS_ENCRYPTION_KEY_FILE") or (KEYS_DIR / "attendance.key"))

# Product identity. The browser header, the API metadata and the release banner
# all read it from here, so a new release changes one line rather than nine files.
PRODUCT_NAME = "MTR Attendance and Uniform Management System"
PRODUCT_SHORT = "MTRAUMS"
RELEASE_VERSION = "2.1"

YUNET_MODEL = FACE_MODELS_DIR / "face_detection_yunet_2023mar.onnx"
ARCFACE_MODEL = FACE_MODELS_DIR / "face_embedding_arcface_w600k_mbf.onnx"
# Relative to models/, so FRS_UNIFORM_MODEL=uniform/uniform_best.pt is also valid.
UNIFORM_MODEL = MODELS_DIR / Path(os.getenv("FRS_UNIFORM_MODEL", "uniform/uniform_best.pt"))

EMBEDDING_DIM = 512
EMBEDDING_VERSION = "arcface_w600k_mbf"
LEGACY_EMBEDDING_VERSION = "dlib_face_recognition"


def _number(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _integer(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# Detection quality gates. YuNet score is the detector confidence; FACE_MIN_PX
# rejects faces too small for a reliable 512-d embedding.
FACE_DETECT_SCORE = _number("FRS_FACE_SCORE", 0.75)
FACE_NMS = _number("FRS_FACE_NMS", 0.35)
FACE_MAX_FACES = _integer("FRS_FACE_MAX_FACES", 8)
FACE_MIN_PX = _integer("FRS_FACE_MIN_PX", 64)
INFER_SIZE = _integer("FRS_INFER_SIZE", 768)

# Far-field escalation. YuNet does report a box for a face of 30-40 px, but the
# embedding from those pixels is mush, so the fast pass throws such faces away and
# a student standing two metres back reads as an empty room. The hunt pass keeps the
# small boxes, cuts a square around each one, enlarges it to a fixed size and lifts
# contrast before asking again - which is what the recogniser actually needs. Tiles
# cover the case where the frame is so crowded or so far that not even a seed box
# appeared. Only runs when the fast pass found nobody.
FACE_HUNT_MIN_PX = _integer("FRS_FACE_HUNT_MIN_PX", 24)
FACE_HUNT_SCORE = _number("FRS_FACE_HUNT_SCORE", 0.60)
FACE_HUNT_TARGET = _integer("FRS_FACE_HUNT_TARGET", 384)
FACE_HUNT_CROP = _number("FRS_FACE_HUNT_CROP", 4.0)
FACE_HUNT_TILES = _integer("FRS_FACE_HUNT_TILES", 2)
# A hunt costs roughly 100 ms, so it may not run on every streamed frame. After a
# hunt that found nobody the wait is long - an empty room must stay cheap. After one
# that found somebody it is short, because that person is standing right there and
# their box has to stay on the screen instead of flickering once a second.
FACE_HUNT_COOLDOWN_MS = _integer("FRS_FACE_HUNT_COOLDOWN_MS", 700)
FACE_HUNT_RETRY_MS = _integer("FRS_FACE_HUNT_RETRY_MS", 120)
# Pixels that had to be enlarged to be recognised carry less evidence, so a hunt
# face has to beat the threshold by this much more than a close-up one.
FACE_HUNT_MARGIN = _number("FRS_FACE_HUNT_MARGIN", 0.04)

# --- kiosk session -----------------------------------------------------------
# The kiosk locks onto one student and judges their uniform across frames. These are
# the fallbacks; the live values are edited on the dashboard's Settings page and kept
# in the database, because the right hold depends on how the room is set up.
KIOSK_SESSION_SECONDS = _number("FRS_KIOSK_SESSION_SECONDS", 30)
# How long the lock survives an empty frame: long enough for the detector to blink,
# short enough that a student who walks off does not keep the kiosk from the next one.
KIOSK_SESSION_HOLD_SECONDS = _number("FRS_KIOSK_SESSION_HOLD_SECONDS", 4)
# How long the finished card stays up before the kiosk looks for the next student.
KIOSK_SESSION_RESET_SECONDS = _number("FRS_KIOSK_SESSION_RESET_SECONDS", 3)

# Cosine-similarity match threshold (higher = stricter). 0.50 is a good default
# for a 5-pose enrollment; verified with scripts/verify_face_engine.py.
FACE_MATCH_THRESHOLD = _number("FRS_FACE_MATCH", 0.50)
FACE_MATCH_MIN = 0.35
FACE_MATCH_MAX = 0.70
# A second candidate this close to the best one is treated as ambiguous.
FACE_AMBIGUITY_MARGIN = _number("FRS_FACE_MARGIN", 0.04)

# Uniform detector
UNIFORM_CONF = _number("FRS_UNIFORM_CONF", 0.40)
# 416 measured better than 640 on the validation split (mAP@50 0.751 vs 0.721) at
# less than half the latency, because the uniform items are large objects.
UNIFORM_IMG_SIZE = _integer("FRS_UNIFORM_IMG_SIZE", 416)
# YOLO knows categories, not colours, so the blue-shirt / black-trousers rules in
# app/uniform.py need one extra HSV pass over each box.
UNIFORM_COLOUR_CHECK = os.getenv("FRS_UNIFORM_COLOUR_CHECK", "true").lower() not in {"0", "false", "no", "off"}

EVIDENCE_RETENTION_DAYS = _integer("FRS_EVIDENCE_DAYS", 30)

# --- e-mail ------------------------------------------------------------------
# These are the .env defaults. The Settings page can store its own copy of the
# same values in the database (the password encrypted with the biometric key),
# and apply_email_settings() below is what merges the two. Values the dashboard
# cannot edit - display name, subject prefix, organisation, support address -
# stay here only.
SMTP_HOST = os.getenv("FRS_SMTP_HOST", "").strip()
SMTP_PORT = _integer("FRS_SMTP_PORT", 587)
# starttls (port 587) is the common case; ssl is the legacy port-465 tunnel;
# none is for a relay on a trusted internal network.
SMTP_SECURITY = os.getenv("FRS_SMTP_SECURITY", "starttls").strip().lower()
SMTP_USERNAME = os.getenv("FRS_SMTP_USER", "").strip()
SMTP_PASSWORD = os.getenv("FRS_SMTP_PASSWORD", "")
SMTP_TIMEOUT_SECONDS = _integer("FRS_SMTP_TIMEOUT", 20)
EMAIL_FROM = os.getenv("FRS_EMAIL_FROM", "").strip() or SMTP_USERNAME
EMAIL_FROM_NAME = os.getenv("FRS_EMAIL_FROM_NAME", PRODUCT_SHORT).strip()
EMAIL_SUBJECT_PREFIX = os.getenv("FRS_EMAIL_SUBJECT_PREFIX", "[MTRAUMS]").strip()
# Printed in the footer so a student can reply to a human, not to the robot.
EMAIL_SUPPORT_ADDRESS = os.getenv("FRS_EMAIL_SUPPORT", "").strip()
EMAIL_ORGANISATION = os.getenv("FRS_EMAIL_ORGANISATION", PRODUCT_SHORT).strip()
# A queued mail that keeps failing is retried with a growing delay until this
# many attempts have been used, then it is reported as failed on the dashboard.
EMAIL_MAX_ATTEMPTS = _integer("FRS_EMAIL_ATTEMPTS", 5)

# How often one student is mailed. `daily` is one message a day, from their first
# recorded visit; `every_visit` sends one for every session the kiosk closes, so a
# student who comes in for each period is told about each one. The choice lives on
# the Delivery panel - this is only the default a fresh database starts with.
EMAIL_FREQUENCIES = ("daily", "every_visit")
EMAIL_FREQUENCY = os.getenv("FRS_EMAIL_FREQUENCY", "daily").strip().lower()
if EMAIL_FREQUENCY not in EMAIL_FREQUENCIES:
    EMAIL_FREQUENCY = "daily"

# The six values the Settings page can edit, and the .env defaults they fall back
# to. The snapshot is taken here - before anything is applied - so switching to a
# database that holds no mail settings returns to this file rather than to the
# values the previous database was using.
EMAIL_EDITABLE = ("SMTP_HOST", "SMTP_PORT", "SMTP_SECURITY", "SMTP_USERNAME",
                  "SMTP_PASSWORD", "EMAIL_FROM")
ENV_EMAIL_DEFAULTS = {name: globals()[name] for name in EMAIL_EDITABLE}


def apply_email_settings(values: dict[str, object]) -> None:
    """Use the stored SMTP settings, keeping .env wherever nothing is stored."""
    for name in EMAIL_EDITABLE:
        stored = values.get(name)
        value = ENV_EMAIL_DEFAULTS[name] if stored in (None, "") else stored
        if name == "SMTP_PORT":
            try:
                value = int(str(value).strip())
            except (TypeError, ValueError):
                value = ENV_EMAIL_DEFAULTS[name]
        if name == "SMTP_SECURITY":
            value = str(value).strip().lower()
            if value not in {"starttls", "ssl", "none"}:
                value = ENV_EMAIL_DEFAULTS[name]
        globals()[name] = value


def _on(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


# Tests build the app without waiting for the models to warm up. Only an explicit
# truthy value skips it; an unset variable must leave the kiosk warming up.
SKIP_WARMUP = _on("FRS_SKIP_WARMUP")


def ensure_dirs() -> None:
    """Create the folders the running system writes into. Model folders are filled by scripts/."""
    for directory in (DATA_DIR, DATABASES_DIR, EVIDENCE_DIR, KEYS_DIR, BACKUPS_DIR,
                      ARCHIVES_DIR, MODELS_DIR, FACE_MODELS_DIR, UNIFORM_MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

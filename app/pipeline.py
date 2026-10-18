"""Per-frame analysis: detect, align, embed, match, and check the uniform.

The kiosk and the enrollment camera both go through this module so a frame is
always interpreted the same way. Inference is CPU-bound, so callers must run
`analyze` in a worker thread rather than on the event loop.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import numpy as np

from . import config, face_engine
from .uniform import UNIFORM_CLASSES, UniformDetector

NO_FACE = "no_face"
MULTIPLE_FACES = "multiple_faces"
LOW_QUALITY = "low_quality"
UNKNOWN = "unknown"
MATCHED = "matched"
ENGINE_OFF = "engine_unavailable"
NEEDS_REENROLLMENT = "needs_reenrollment"
# The uniform pass is skipped until a person is in frame.
AWAITING_FACE = "awaiting_face"


class Gallery:
    """Decrypted student embeddings, cached because decryption is not free."""

    def __init__(self, database):
        self.database = database
        self._lock = threading.Lock()
        self._stamp = 0.0
        self._ids: list[int] = []
        self._matrix = np.empty((0, config.EMBEDDING_DIM), dtype=np.float32)
        self._people: dict[int, dict[str, Any]] = {}
        self._legacy = 0
        self._unreadable = 0

    def invalidate(self) -> None:
        with self._lock:
            self._stamp = 0.0

    def snapshot(self) -> tuple[list[int], np.ndarray, dict[int, dict[str, Any]], int]:
        with self._lock:
            fresh = time.time() - self._stamp < 3.0 and self._matrix.size
            if not fresh:
                self._reload()
            return list(self._ids), self._matrix, dict(self._people), self._legacy

    def unreadable_templates(self) -> int:
        """Students this computer cannot recognise because their vectors were written elsewhere."""
        self.snapshot()
        with self._lock:
            return self._unreadable

    def _reload(self) -> None:
        database = self.database
        rows = database.all(
            "SELECT id, student_id, full_name, department, embedding_json, accuracy_samples_json, "
            "embedding_version, pose_count FROM students WHERE active=1 AND embedding_json IS NOT NULL"
        )
        ids: list[int] = []
        vectors: list[np.ndarray] = []
        people: dict[int, dict[str, Any]] = {}
        legacy = 0
        unreadable = 0
        for row in rows:
            if row["embedding_version"] == config.LEGACY_EMBEDDING_VERSION:
                legacy += 1
                continue
            own = _parse_embeddings(database.decrypt_text(row["embedding_json"]))
            own += _parse_embeddings(database.decrypt_text(row["accuracy_samples_json"]))
            if not own:
                unreadable += 1
                continue
            ids.extend([row["id"]] * len(own))
            vectors.extend(own)
            people[row["id"]] = {
                "row_id": row["id"],
                "student_id": row["student_id"],
                "full_name": row["full_name"],
                "department": row["department"],
                "poses": row["pose_count"] or 0,
            }
        self._ids = ids
        self._people = people
        self._legacy = legacy
        # decrypt_text() hands back the stored text when this computer's key cannot open
        # it, so a database copied from another laptop loads as an empty gallery here.
        self._unreadable = unreadable
        if ids:
            stacked = np.vstack(vectors).astype(np.float32)
            self._matrix = stacked / np.linalg.norm(stacked, axis=1, keepdims=True)
        else:
            self._matrix = np.empty((0, config.EMBEDDING_DIM), dtype=np.float32)
        self._stamp = time.time()


def _parse_embeddings(value: str | None) -> list[np.ndarray]:
    """Accept [[...]], [...] or a single vector; reject wrong dimensions."""
    if not value:
        return []
    try:
        data = json.loads(value)
    except (TypeError, ValueError):
        return []
    if isinstance(data, list) and data and not isinstance(data[0], list):
        data = [data]
    vectors: list[np.ndarray] = []
    for item in data or []:
        if isinstance(item, list) and len(item) == config.EMBEDDING_DIM:
            vectors.append(np.asarray(item, dtype=np.float32))
    return vectors


def _face_area(face: face_engine.Face) -> int:
    x1, y1, x2, y2 = face.box
    return max(0, x2 - x1) * max(0, y2 - y1)


def anchor_face_box(faces, payload_faces=(),
                    preferred_row: int | None = None) -> tuple[int, int, int, int] | None:
    """Whose uniform is being graded: the locked student, else the student who matched.

    Face boxes come back in the frame's own pixels, so the uniform detector can
    use the box as it is. While the kiosk holds a session the locked student wins
    even when a bystander is closer to the lens; with no session and no match, the
    biggest face in shot is the person at the camera and the rest are bystanders.
    """
    if not faces:
        return None
    if preferred_row is not None:
        for face, entry in zip(faces, payload_faces):
            if (entry.get("match") or {}).get("row_id") == preferred_row:
                return tuple(face.box)
    matched = [face for face, entry in zip(faces, payload_faces) if entry.get("state") == MATCHED]
    if len(matched) == 1:
        return tuple(matched[0].box)
    return tuple(max(faces, key=_face_area).box)


class Pipeline:
    def __init__(self, engine: face_engine.FaceEngine, uniform: UniformDetector, database):
        self.engine = engine
        self.uniform = uniform
        self.gallery = Gallery(database)
        self.database = database
        self._warmed = False

    def warmup(self) -> None:
        if self._warmed:
            return
        self.engine.load()
        self.engine.warmup()
        self.uniform.load()
        self.uniform.warmup()
        self._warmed = True

    def threshold(self) -> float:
        try:
            value = float(self.database.setting("recognition_threshold", str(config.FACE_MATCH_THRESHOLD)))
        except (TypeError, ValueError):
            return config.FACE_MATCH_THRESHOLD
        return min(max(value, config.FACE_MATCH_MIN), config.FACE_MATCH_MAX)

    def encode_enrollment(self, image_bytes: bytes) -> np.ndarray:
        """Return a 512-d embedding, or raise ValueError with a usable message."""
        self.engine.load()
        if not self.engine.available:
            raise RuntimeError("Face engine unavailable: " + (self.engine.error or "unknown error"))
        return self.engine.encode_single_face(image_bytes)

    def analyze(self, image_bytes: bytes, include_uniform: bool = True,
                anchor_row: int | None = None) -> dict[str, Any]:
        started = time.perf_counter()
        self.engine.load()
        if not self.engine.available:
            return {"status": ENGINE_OFF, "message": self.engine.error or "Face engine unavailable.",
                    "faces": [], "uniform": {}, "timings": {}}

        threshold = self.threshold()
        ids, matrix, people, legacy = self.gallery.snapshot()

        face_started = time.perf_counter()
        original, faces, width, height = self.engine.detect_in_bytes(image_bytes, embed=True)
        face_seconds = time.perf_counter() - face_started

        payload_faces = []
        for face in faces:
            entry: dict[str, Any] = face.as_dict()
            entry["normalized"] = face.normalized(width, height)
            if face.embedding is None:
                entry.update({"match": None, "state": "no_embedding"})
                payload_faces.append(entry)
                continue
            # Enlarged pixels are still the same pixels: a face the hunt pass had to
            # zoom into is not held to the same bar as one that walked up to the camera.
            limit = threshold + (config.FACE_HUNT_MARGIN if face.origin == "hunt" else 0.0)
            found = face_engine.match(face.embedding, ids, matrix, limit) if ids else None
            if found:
                row_id, similarity, second = found
                person = people.get(row_id, {})
                entry["match"] = {
                    "row_id": row_id,
                    "student_id": person.get("student_id"),
                    "full_name": person.get("full_name"),
                    "department": person.get("department"),
                    "similarity": round(similarity, 3),
                    "runner_up": round(second, 3),
                }
                entry["state"] = MATCHED
            else:
                entry["match"] = None
                entry["state"] = UNKNOWN
            payload_faces.append(entry)

        # YOLO is the expensive half of a frame and a uniform only matters once
        # somebody is actually in front of the camera, so an empty scene skips it.
        # The face box goes with the call because clothing only counts as worn when
        # it hangs off that face.
        uniform_payload: dict[str, Any] = {}
        uniform_result = None
        uniform_seconds = 0.0
        if include_uniform:
            if faces:
                anchor = anchor_face_box(faces, payload_faces, anchor_row)
                uniform_started = time.perf_counter()
                uniform_result = self.uniform.detect(image_bytes, face_box=anchor)
                uniform_seconds = time.perf_counter() - uniform_started
            else:
                uniform_payload = {"available": self.uniform.model_version != "unavailable",
                                   "overall_status": AWAITING_FACE,
                                   "coverage": "unknown", "failure_reason": "", "reason": "",
                                   "model_version": self.uniform.model_version, "missing": [],
                                   "not_worn": [], "colour_issues": [],
                                   "statuses": {name: "not_detected" for name in UNIFORM_CLASSES},
                                   "confidence": {}, "items": [], "unworn": []}

        matched = [entry for entry in payload_faces if entry.get("state") == MATCHED]
        if not payload_faces:
            status, message = NO_FACE, "No face detected. Look at the camera and stay still."
        elif len(payload_faces) > 1 and not matched:
            status, message = MULTIPLE_FACES, "Multiple faces detected. Only one person should be in frame."
        elif matched:
            status, message = MATCHED, "Face recognised."
        else:
            status, message = UNKNOWN, "Face not recognised. Attendance was not recorded."

        if payload_faces and status != MATCHED:
            if max((face.quality or 0) for face in faces) < 0.12:
                message = "Image is too blurry for a reliable match. Hold still."
                status = status if status == NO_FACE else LOW_QUALITY
            elif any(face.origin == "hunt" for face in faces):
                # The zoom pass found somebody, which is better than nothing, but a
                # face this small is not worth recording attendance against.
                message = "You are too far from the camera to read you firmly. Step closer."

        if not ids:
            message = ("No students are enrolled for the new engine yet."
                       if not legacy else
                       f"{legacy} student(s) still hold legacy face data and need one re-enrollment.")
            status = NEEDS_REENROLLMENT if legacy else NO_FACE

        if uniform_result is not None:
            uniform_payload = uniform_result.as_payload()

        return {
            "status": status,
            "message": message,
            "faces": payload_faces,
            "uniform": uniform_payload,
            "size": [width, height],
            "threshold": round(threshold, 3),
            "enrolled": len(people),
            "_raw_faces": faces,
            "_uniform_result": uniform_result,
            "timings": {
                "face_ms": round(face_seconds * 1000),
                "uniform_ms": round(uniform_seconds * 1000),
                "total_ms": round((time.perf_counter() - started) * 1000),
            },
        }

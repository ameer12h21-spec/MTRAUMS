"""Behaviour tests for the attendance kiosk.

These cover the web API, the matching rules and the data layer with fake
engines, so the suite runs in seconds. scripts/smoke_test.py exercises the same
flows against the real YuNet, ArcFace and YOLO weights.
"""

from __future__ import annotations

import io
import json
import logging
import sqlite3
import sys
import time
import types
import zipfile
from datetime import timedelta, timezone

from cryptography.fernet import Fernet
import numpy as np
import pytest

from app import config, face_engine, reports
from app.database import Database
from app.main import DATABASE
from app.pipeline import Gallery, anchor_face_box
from app.security import hash_password, password_is_valid, verify_password
from app.uniform import (
    COLOUR_RULES,
    UNIFORM_CLASSES,
    Detection,
    UniformDetector,
    UniformResult,
    associate_worn,
    _apply_colour,
    _coverage,
    _status,
    check_colour,
    read_colour,
)

from conftest import (  # noqa: E402
    PASSWORD,
    SHIRT_BOX,
    SWATCHES,
    colour_patch,
    face,
    jpeg,
    noise,
    reset_database,
    vector,
)


# ------------------------------------------------------------------- security
def test_password_hash_round_trip():
    encoded = hash_password("Correct-Horse-9")
    assert encoded.startswith("pbkdf2_sha256$")
    assert verify_password("Correct-Horse-9", encoded)
    assert not verify_password("correct-horse-9", encoded)
    assert not verify_password("anything", "not-a-hash")


def test_password_policy_requires_length_case_and_digit():
    assert password_is_valid("short1A")[0] is False
    assert password_is_valid("alllowercase1")[0] is False
    assert password_is_valid("NoDigitsHere")[0] is False
    assert password_is_valid("Final-Project-2026")[0] is True


# ------------------------------------------------------------------ auth flow
def test_login_sets_a_session_and_me_reports_the_user(admin):
    me = admin.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["username"] == "admin"
    assert me.json()["database"].endswith(".db")


def test_wrong_password_is_rejected(client):
    response = client.post("/api/auth/login", json={"username": "admin", "password": "wrong-password"})
    assert response.status_code == 401


def test_a_fresh_database_signs_straight_into_the_dashboard(client):
    """An initial password is a password like any other: nothing forces a change."""
    login = client.post("/api/auth/login", json={"username": "admin", "password": PASSWORD})
    assert login.status_code == 200
    assert login.json() == {"username": "admin", "database": DATABASE.path.name}
    assert client.get("/api/students").status_code == 200


def test_change_password_rejects_a_weak_replacement(admin):
    response = admin.post("/api/auth/change-password",
                          json={"current_password": PASSWORD, "new_password": "short"})
    assert response.status_code == 400
    assert admin.post("/api/auth/login",
                      json={"username": "admin", "password": "short"}).status_code == 401


def test_logout_ends_the_session(admin):
    admin.post("/api/auth/logout")
    assert admin.get("/api/auth/me").status_code == 401


def test_unauthenticated_requests_are_rejected(client):
    assert client.get("/api/students").status_code == 401
    assert client.get("/api/attendance").status_code == 401


# -------------------------------------------------------------- students crud
def test_student_lifecycle_create_update_archive_restore_delete(admin, student):
    updated = admin.put(f"/api/students/{student}",
                        json={"student_id": "CSE-002", "full_name": "Ada Byron",
                              "department": "Mathematics", "email": ""})
    assert updated.status_code == 200
    assert admin.get("/api/students").json()[0]["full_name"] == "Ada Byron"

    assert admin.delete(f"/api/students/{student}").status_code == 200
    assert admin.get("/api/students").json() == []
    assert any(row["id"] == student for row in admin.get("/api/students/archived").json())

    assert admin.post(f"/api/students/{student}/restore").status_code == 200
    assert admin.get("/api/students").json()[0]["id"] == student

    admin.delete(f"/api/students/{student}")
    assert admin.delete(f"/api/students/{student}/permanent").json()["deleted"] is True
    assert admin.get(f"/api/students/{student}/profile").status_code == 404


def test_duplicate_student_id_is_refused(admin, student):
    admin.post("/api/students", json={"student_id": "CSE-002", "full_name": "Grace Hopper"})
    clash = admin.post("/api/students", json={"student_id": "CSE-002", "full_name": "Other Name"})
    assert clash.status_code == 409


def test_student_payload_validation(admin):
    assert admin.post("/api/students", json={"student_id": "", "full_name": "No Id"}).status_code == 422
    assert admin.post("/api/students", json={"student_id": "X" * 33, "full_name": "Long Id"}).status_code == 422
    assert admin.post("/api/students", json={"student_id": "OK-1", "full_name": "A"}).status_code == 422


def test_whitespace_is_stripped_from_student_details(admin):
    created = admin.post("/api/students", json={"student_id": "  CSE-009  ", "full_name": "  Alan Turing  "})
    assert created.json()["student_id"] == "CSE-009"
    assert admin.get("/api/students").json()[0]["full_name"] == "Alan Turing"


def test_biometric_fields_never_leave_the_api(admin, enrolled_student):
    listing = admin.get("/api/students").json()[0]
    profile = admin.get(f"/api/students/{enrolled_student}/profile").json()
    for payload in (listing, profile):
        assert "embedding_json" not in payload
        assert "enrollment_samples_json" not in payload
    assert str(vector(1)[0]) not in json.dumps(listing) + json.dumps(profile)


# -------------------------------------------------------------------- gallery
def _foreign_template() -> str:
    """A stored face vector the way another laptop would write it: encrypted with its own key."""
    return Fernet(Fernet.generate_key()).encrypt(
        json.dumps([[0.1] * config.EMBEDDING_DIM]).encode("utf-8")).decode("ascii")


def test_gallery_ignores_legacy_engine_vectors(enrolled_student):
    DATABASE.execute("UPDATE students SET embedding_version=? WHERE id=?",
                     (config.LEGACY_EMBEDDING_VERSION, enrolled_student))
    ids, matrix, _, legacy = Gallery(DATABASE).snapshot()
    assert ids == []
    assert legacy == 1
    assert matrix.shape == (0, config.EMBEDDING_DIM)


def test_gallery_loads_current_vectors(enrolled_student):
    ids, matrix, people, legacy = Gallery(DATABASE).snapshot()
    assert legacy == 0
    assert len(ids) == 5
    assert people[enrolled_student]["full_name"] == "Ada Lovelace"
    assert np.isclose(np.linalg.norm(matrix[0]), 1.0)


def test_archived_students_leave_the_gallery(admin, enrolled_student):
    admin.delete(f"/api/students/{enrolled_student}")
    assert Gallery(DATABASE).snapshot()[0] == []


def test_malformed_embedding_json_is_skipped(enrolled_student):
    DATABASE.execute("UPDATE students SET embedding_json=? WHERE id=?",
                     (DATABASE.encrypt_text("not json"), enrolled_student))
    ids, matrix, _, _ = Gallery(DATABASE).snapshot()
    assert ids == [] and matrix.size == 0


def test_a_template_written_by_another_laptop_is_counted(enrolled_student):
    """A forwarded database carries vectors this computer's key cannot open."""
    DATABASE.execute("UPDATE students SET embedding_json=? WHERE id=?",
                     (_foreign_template(), enrolled_student))
    gallery = Gallery(DATABASE)
    assert gallery.snapshot()[0] == []
    assert gallery.unreadable_templates() == 1


def test_diagnostics_explains_a_forwarded_database(admin, enrolled_student):
    from app import main

    DATABASE.execute("UPDATE students SET embedding_json=? WHERE id=?",
                     (_foreign_template(), enrolled_student))
    main.PIPELINE.gallery.invalidate()
    report = admin.get("/api/diagnostics").json()
    assert report["unreadable_templates"] == 1
    assert any("encryption key" in line for line in report["recommendations"])
    main.PIPELINE.gallery.invalidate()


def test_our_own_students_are_never_reported_unreadable(enrolled_student):
    assert Gallery(DATABASE).unreadable_templates() == 0


# ------------------------------------------------------------------- matching
def test_match_returns_the_best_candidate():
    a, b = np.asarray(vector(1), np.float32), np.asarray(vector(2), np.float32)
    found = face_engine.match(a * 0.98, [1, 2], np.vstack([a, b]), 0.5)
    assert found is not None and found[0] == 1
    assert found[1] > found[2]


def test_match_rejects_below_threshold():
    gallery = np.vstack([np.asarray(vector(1), np.float32)])
    assert face_engine.match(np.asarray(vector(2), np.float32), [1], gallery, 0.5) is None


def test_match_rejects_two_different_people_that_look_alike():
    a = np.asarray(vector(1), np.float32)
    near = (a + noise(7, 0.002))
    gallery = np.vstack([a, near / np.linalg.norm(near)])
    assert face_engine.match(a.copy(), [1, 2], gallery, 0.5) is None


def test_repeated_poses_of_one_person_are_not_ambiguity():
    a = np.asarray(vector(1), np.float32)
    variant = a + noise(3, 0.05)
    found = face_engine.match(a.copy(), [5, 5], np.vstack([a, variant / np.linalg.norm(variant)]), 0.5)
    assert found is not None and found[0] == 5


# -------------------------------------------------------------- analysis flow
def test_recognize_reports_boxes_and_records_attendance(admin, enrolled_student, pipeline):
    response = admin.post("/api/recognition/recognize?uniform=true",
                          files={"image": ("frame.jpg", jpeg(), "image/jpeg")})
    payload = response.json()
    assert payload["status"] == "matched"
    box = payload["faces"][0]
    assert box["state"] == "matched"
    assert box["normalized"] == [200 / 640, 100 / 480, 320 / 640, 300 / 480]
    assert box["match"]["full_name"] == "Ada Lovelace"
    assert box["match"]["similarity"] == pytest.approx(1.0, abs=1e-3)
    assert payload["uniform"]["items"][0]["box"] == [10, 10, 300, 240]
    assert payload["attendance"]["result"] == "present"
    assert "_raw_faces" not in payload and "_uniform_result" not in payload
    assert admin.get("/api/attendance").json()[0]["student_id"] == "CSE-001"


def test_recognize_records_a_person_only_once_per_day(admin, enrolled_student, pipeline):
    url = "/api/recognition/recognize?uniform=false"
    first = admin.post(url, files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    second = admin.post(url, files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    assert first["attendance"]["result"] == "present"
    assert second["attendance"]["result"] == "repeat"
    assert len(admin.get("/api/attendance").json()) == 1


def test_live_websocket_pushes_boxes_without_writing_attendance(admin, enrolled_student, pipeline):
    with admin.websocket_connect("/ws/live?mode=preview") as socket:
        socket.send_bytes(jpeg().read())
        result = socket.receive_json()
    assert result["faces"][0]["normalized"][2] == pytest.approx(320 / 640)
    assert "attendance" not in result
    assert admin.get("/api/attendance").json() == []


def test_kiosk_websocket_records_attendance(admin, enrolled_student, pipeline):
    with admin.websocket_connect("/ws/live?mode=kiosk") as socket:
        socket.send_bytes(jpeg().read())
        result = socket.receive_json()
    assert result["attendance"]["result"] == "present"


def test_kiosk_session_accumulates_one_student_across_frames(admin, enrolled_student, pipeline):
    """The kiosk locks on the student and fills the checklist frame by frame."""
    with admin.websocket_connect("/ws/live?mode=kiosk") as socket:
        pipeline.uniform.items = ("uniform_shirt",)
        socket.send_bytes(jpeg().read())
        first = socket.receive_json()["session"]
        assert first["locked"] is True and first["phase"] == "checking"
        assert first["student"]["full_name"] == "Ada Lovelace"
        assert first["seen"] == ["uniform_shirt"]

        pipeline.uniform.items = ("uniform_shirt", "uniform_pants")
        socket.send_bytes(jpeg().read())
        second = socket.receive_json()["session"]
        assert second["seen"] == ["uniform_shirt", "uniform_pants"]
        assert second["final"] is False

        # Nothing is stored or mailed while the student is still being checked.
        assert admin.get("/api/uniform-records").json() == []
    assert len(admin.get("/api/attendance").json()) == 1  # locked once, not per frame


def test_kiosk_session_finishes_when_it_has_seen_every_item(admin, enrolled_student, pipeline):
    with admin.websocket_connect("/ws/live?mode=kiosk") as socket:
        pipeline.uniform.items = UNIFORM_CLASSES
        socket.send_bytes(jpeg().read())
        session = socket.receive_json()["session"]
    assert session["phase"] == "complete" and session["final"] is True
    assert session["pending"] == [] and session["overall_status"] == "complete"
    assert session["saved"] is True
    row = admin.get("/api/uniform-records").json()[0]
    assert [row[f"{name}_status"] for name in UNIFORM_CLASSES] == ["present"] * len(UNIFORM_CLASSES)
    assert row["overall_status"] == "complete"


def test_kiosk_session_keeps_what_it_saw_when_the_student_walks_away(admin, enrolled_student, pipeline):
    """A student who leaves mid-check still gets the frames gathered so far stored."""
    admin.put("/api/settings", json={"recognition_threshold": 0.5, "session_minutes": 30,
                                     "kiosk_session_seconds": 30, "kiosk_session_hold_seconds": 1,
                                     "kiosk_session_reset_seconds": 1})
    with admin.websocket_connect("/ws/live?mode=kiosk") as socket:
        pipeline.uniform.items = ("uniform_shirt",)
        socket.send_bytes(jpeg().read())
        assert socket.receive_json()["session"]["seen"] == ["uniform_shirt"]

        pipeline.engine.detected = []  # the student has left the frame
        time.sleep(1.3)
        pipeline.uniform.items = UNIFORM_CLASSES
        socket.send_bytes(jpeg().read())
        session = socket.receive_json()["session"]

    assert session["phase"] == "incomplete" and session["final"] is True
    assert session["seen"] == ["uniform_shirt"]  # the empty frame cannot add anything
    assert session["overall_status"] == "partial" and session["saved"] is True
    assert session["mail"] is not None  # the close asked for the daily mail
    row = admin.get("/api/uniform-records").json()[0]
    assert row["uniform_shirt_status"] == "present" and row["overall_status"] == "partial"


def test_kiosk_session_reports_a_wrong_colour_as_non_uniform(admin, enrolled_student, pipeline):
    """A confirmed wrong colour ends the check - the answer is already known."""
    with admin.websocket_connect("/ws/live?mode=kiosk") as socket:
        pipeline.uniform.wrong_colour = True
        socket.send_bytes(jpeg().read())
        assert socket.receive_json()["session"]["phase"] == "checking"  # one read proves nothing

        socket.send_bytes(jpeg().read())
        session = socket.receive_json()["session"]
    assert session["phase"] == "non_uniform" and session["overall_status"] == "colour_violation"
    assert session["wrong_colour"] == ["uniform_shirt"]
    assert "tie" in session["pending"]  # stopped before the rest of the uniform was seen
    assert session["colour_notes"]["uniform_shirt"] == "Uniform shirt is black, expected blue"
    row = admin.get("/api/uniform-records").json()[0]
    assert row["uniform_shirt_status"] == "wrong_colour"
    assert "Uniform shirt is black, expected blue" in row["failure_reason"]


def test_kiosk_session_hands_back_to_searching_after_a_student(admin, enrolled_student, pipeline):
    """The closed card holds for a moment, then the kiosk looks for the next student."""
    admin.put("/api/settings", json={"recognition_threshold": 0.5, "session_minutes": 30,
                                     "kiosk_session_hold_seconds": 1, "kiosk_session_reset_seconds": 1})
    with admin.websocket_connect("/ws/live?mode=kiosk") as socket:
        pipeline.engine.detected = []
        socket.send_bytes(jpeg().read())
        assert socket.receive_json()["session"] is None  # idle: still looking

        pipeline.engine.detected = None
        socket.send_bytes(jpeg().read())
        assert socket.receive_json()["session"]["locked"] is True

        pipeline.engine.detected = []
        time.sleep(1.3)
        socket.send_bytes(jpeg().read())
        closed = socket.receive_json()["session"]
        assert closed["final"] is True

        socket.send_bytes(jpeg().read())
        held = socket.receive_json()["session"]
        assert held["final"] is True and held["student"]["row_id"] == closed["student"]["row_id"]

        time.sleep(1.2)  # the card has been shown long enough
        pipeline.engine.detected = None
        socket.send_bytes(jpeg().read())
        started = socket.receive_json()["session"]
        assert started["phase"] == "checking" and started["locked"] is True


def test_unknown_face_does_not_create_attendance(admin, enrolled_student, pipeline):
    pipeline.engine.detected = [face(seed=9)]
    payload = admin.post("/api/recognition/recognize?uniform=false",
                         files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    assert payload["status"] == "unknown"
    assert "attendance" not in payload
    assert admin.get("/api/attendance").json() == []


def test_no_face_and_multiple_faces_are_distinguished(admin, enrolled_student, pipeline):
    pipeline.engine.detected = []
    empty = admin.post("/api/recognition/recognize?uniform=false",
                       files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    assert empty["status"] == "no_face"

    pipeline.engine.detected = [face(box=(10, 10, 90, 90), seed=8), face(box=(200, 200, 290, 290), seed=9)]
    crowd = admin.post("/api/recognition/recognize?uniform=false",
                       files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    assert crowd["status"] == "multiple_faces"
    assert len(crowd["faces"]) == 2


def test_one_known_and_one_unknown_face_still_marks_the_known_one(admin, enrolled_student, pipeline):
    pipeline.engine.detected = [face(box=(10, 10, 90, 90), seed=9), face(box=(200, 200, 290, 290), seed=1)]
    payload = admin.post("/api/recognition/recognize?uniform=false",
                         files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    assert payload["status"] == "matched"
    assert [item["state"] for item in payload["faces"]] == ["unknown", "matched"]


def test_blurry_frame_is_reported_as_low_quality(admin, enrolled_student, pipeline):
    pipeline.engine.detected = [face(seed=9, quality=0.01)]
    payload = admin.post("/api/recognition/recognize?uniform=false",
                         files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    assert payload["status"] == "low_quality"
    assert "blurry" in payload["message"].lower()


def test_uniform_can_be_switched_off_for_speed(admin, enrolled_student, pipeline):
    pipeline.uniform.available = False
    pipeline.load_calls = pipeline.uniform.load_calls
    payload = admin.post("/api/recognition/recognize?uniform=false",
                         files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    assert payload["uniform"] == {}


def test_recognize_fails_cleanly_when_the_engine_is_missing(admin, pipeline):
    pipeline.engine.error = "Face model files are missing."
    response = admin.post("/api/recognition/recognize", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    assert response.status_code == 503
    assert "missing" in response.json()["detail"].lower()


def test_legacy_students_are_asked_to_re_enrol(admin, enrolled_student, pipeline):
    DATABASE.execute("UPDATE students SET embedding_version=? WHERE id=?",
                     (config.LEGACY_EMBEDDING_VERSION, enrolled_student))
    Gallery(DATABASE).invalidate()
    pipeline.engine.detected = [face(seed=1)]
    payload = admin.post("/api/recognition/recognize?uniform=false",
                         files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    assert payload["status"] == "needs_reenrollment"
    assert "re-enrollment" in payload["message"]


# ------------------------------------------------------------------ enrollment
def test_enroll_stores_five_poses_and_completes(admin, student, pipeline):
    for pose in ("center", "left", "right", "up"):
        body = admin.post(f"/api/students/{student}/enroll", data={"pose": pose},
                          files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
        assert body["complete"] is False
        assert "Remaining:" in body["message"]
    final = admin.post(f"/api/students/{student}/enroll", data={"pose": "down"},
                       files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    assert final["complete"] is True
    row = admin.get("/api/students").json()[0]
    assert row["sample_count"] == 5
    assert row["needs_reenrollment"] is False
    assert row["sample_poses"] == ["center", "down", "left", "right", "up"]


def test_extra_accuracy_samples_do_not_reset_pose_count(admin, enrolled_student, pipeline):
    body = admin.post(f"/api/students/{enrolled_student}/enroll", data={"pose": "accuracy"},
                      files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    assert body["accuracy_samples"] == 1
    row = admin.get("/api/students").json()[0]
    assert row["sample_count"] == 5 and row["pose_count"] == 5


def test_enroll_requires_exactly_one_face(admin, student, pipeline):
    pipeline.engine.detected = []
    empty = admin.post(f"/api/students/{student}/enroll", data={"pose": "center"},
                       files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    assert empty.status_code == 422 and "no single face" in empty.json()["detail"].lower()

    pipeline.engine.detected = [face(box=(10, 10, 90, 90), seed=1), face(box=(200, 200, 290, 290), seed=2)]
    crowd = admin.post(f"/api/students/{student}/enroll", data={"pose": "center"},
                       files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    assert crowd.status_code == 422 and "one person" in crowd.json()["detail"].lower()


def test_enroll_rejects_unknown_pose_and_unknown_student(admin, student, pipeline):
    assert admin.post(f"/api/students/{student}/enroll", data={"pose": "backwards"},
                      files={"image": ("f.jpg", jpeg(), "image/jpeg")}).status_code == 400
    assert admin.post("/api/students/4242/enroll", data={"pose": "center"},
                      files={"image": ("f.jpg", jpeg(), "image/jpeg")}).status_code == 404


def test_re_enrolling_a_legacy_student_clears_the_old_vectors(admin, enrolled_student, pipeline):
    DATABASE.execute("UPDATE students SET embedding_version=? WHERE id=?",
                     (config.LEGACY_EMBEDDING_VERSION, enrolled_student))
    Gallery(DATABASE).invalidate()
    assert admin.post(f"/api/students/{enrolled_student}/enroll", data={"pose": "center"},
                      files={"image": ("f.jpg", jpeg(), "image/jpeg")}).status_code == 200
    row = DATABASE.one("SELECT embedding_json, enrollment_samples_json, embedding_version "
                       "FROM students WHERE id=?", (enrolled_student,))
    assert row["embedding_json"] is None
    assert json.loads(DATABASE.decrypt_text(row["enrollment_samples_json"])).keys() == {"center"}
    assert row["embedding_version"] == config.EMBEDDING_VERSION


def test_enrollment_writes_stay_encrypted(admin, student, pipeline):
    admin.post(f"/api/students/{student}/enroll", data={"pose": "center"},
               files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    raw = DATABASE.one("SELECT enrollment_samples_json FROM students WHERE id=?", (student,))
    assert raw["enrollment_samples_json"].startswith("gAAAAA")
    assert str(vector(1)[0]) not in raw["enrollment_samples_json"]


def test_preview_returns_boxes_without_embeddings(admin, pipeline):
    payload = admin.post("/api/vision/preview", files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    assert payload["size"] == [640, 480]
    assert payload["faces"][0]["normalized"][0] == pytest.approx(200 / 640)
    assert "embedding" not in json.dumps(payload)


# -------------------------------------------------------------------- uniform
def test_uniform_status_and_coverage_rules():
    assert UniformResult().overall_status == "model_unavailable"
    assert UniformResult(model_version="m.pt").overall_status == "not_detected"

    present = {name: "present" for name in UNIFORM_CLASSES}
    assert UniformResult(model_version="m.pt", statuses=present, coverage="full_body").overall_status == "complete"

    missing_tie = {**present, "tie": "not_detected"}
    assert UniformResult(model_version="m.pt", statuses=missing_tie,
                         coverage="full_body").overall_status == "partial"

    # Framed from the waist up, trousers and shoes cannot be judged, so an
    # upper-body frame with all four visible items is complete.
    upper = UniformResult(model_version="m.pt",
                          statuses={**present, "uniform_pants": "not_detected", "black_shoes": "not_detected"},
                          coverage="upper_body")
    assert upper.overall_status == "complete"
    assert upper.missing_items == []


def test_read_colour_names_a_uniform_shirt_blue():
    reading = read_colour(colour_patch("blue"), SHIRT_BOX)
    assert reading.colour == "blue"
    assert 90 <= reading.hue <= 130


def test_read_colour_names_a_dark_item_without_a_hue():
    image = np.full((400, 400, 3), (30, 30, 30), dtype=np.uint8)
    reading = read_colour(image, (100, 100, 300, 300))
    assert reading.hue < 0
    assert reading.colour == "black"


def test_rules_grade_the_colours_the_uniform_is_actually_made_of():
    blue_shirt = read_colour(colour_patch("blue"), SHIRT_BOX)
    black_shirt = read_colour(colour_patch("black"), SHIRT_BOX)
    red_tie = read_colour(colour_patch("red"), SHIRT_BOX)
    yellow_badge = read_colour(colour_patch("yellow"), SHIRT_BOX)
    dark_trousers = read_colour(colour_patch("black"), SHIRT_BOX)

    assert check_colour(COLOUR_RULES["uniform_shirt"], blue_shirt) is True
    assert check_colour(COLOUR_RULES["uniform_shirt"], black_shirt) is False
    assert check_colour(COLOUR_RULES["tie"], red_tie) is True
    assert check_colour(COLOUR_RULES["department_year_badge"], yellow_badge) is True
    assert check_colour(COLOUR_RULES["uniform_pants"], dark_trousers, blue_shirt.value) is True
    # Light trousers fail both the absolute and the relative halves of the dark rule.
    light = read_colour(colour_patch("white"), SHIRT_BOX)
    assert check_colour(COLOUR_RULES["uniform_pants"], light, blue_shirt.value) is False


def test_a_passing_dark_item_is_named_black_not_a_shade_of_blue():
    """Navy trousers in a dim room are the black trousers the uniform code asks for."""
    image = colour_patch("blue")
    image[140:260, 140:260] = (120, 60, 25)  # dark navy fabric where the trousers are
    shirt = Detection("uniform_shirt", SHIRT_BOX, 0.9)
    pants = Detection("uniform_pants", (140, 140, 260, 260), 0.9)
    _apply_colour(image, {"uniform_shirt": shirt, "uniform_pants": pants})
    assert shirt.colour_ok is True and shirt.colour.colour == "blue"
    assert pants.colour_ok is True
    assert pants.colour.colour == "black"
    assert pants.colour_note == ""


def test_trousers_the_rule_turns_down_keep_the_colour_they_are():
    image = colour_patch("blue")
    image[140:260, 140:260] = SWATCHES["blue"]
    pants = Detection("uniform_pants", (140, 140, 260, 260), 0.9)
    _apply_colour(image, {"uniform_shirt": Detection("uniform_shirt", SHIRT_BOX, 0.9),
                          "uniform_pants": pants})
    assert pants.colour_ok is False
    assert pants.colour.colour == "blue"
    assert pants.colour_note == "Uniform trousers is blue, expected black"


def test_a_present_item_in_the_wrong_colour_is_a_violation():
    detection = Detection("uniform_shirt", SHIRT_BOX, 0.9,
                          colour=read_colour(colour_patch("black"), SHIRT_BOX))
    detection.colour_ok = check_colour(COLOUR_RULES["uniform_shirt"], detection.colour)
    assert _status("uniform_shirt", {"uniform_shirt": detection}) == "wrong_colour"

    statuses = {name: "present" for name in UNIFORM_CLASSES}
    statuses["uniform_shirt"] = "wrong_colour"
    result = UniformResult(model_version="m.pt", statuses=statuses, coverage="full_body",
                           detections=[detection])
    assert result.overall_status == "colour_violation"
    assert result.reason == "Uniform shirt is black, expected blue"

    item = result.as_payload()["items"][0]
    assert item["colour_ok"] is False
    assert item["expected_colour"] == "blue"
    assert "black" in item["note"]


def test_coverage_estimates_the_framing():
    boxes = {"uniform_shirt": Detection("uniform_shirt", (0, 0, 100, 100), 0.9)}
    assert _coverage(boxes, 1000) == "upper_body"
    boxes["uniform_pants"] = Detection("uniform_pants", (0, 100, 100, 600), 0.9)
    assert _coverage(boxes, 1000) == "three_quarter"
    boxes["black_shoes"] = Detection("black_shoes", (0, 600, 100, 900), 0.9)
    assert _coverage(boxes, 1000) == "full_body"


# --------------------------------------------------------- worn vs. just seen
# A student at the kiosk in a 640x480 frame: head along the top, body below it.
STUDENT_FACE = (260, 40, 380, 200)


def dressed(**overrides) -> dict[str, list[Detection]]:
    """The boxes a compliant student standing in front of the camera produces."""
    groups = {
        "uniform_shirt": [Detection("uniform_shirt", (200, 190, 440, 330), 0.90)],
        "tie": [Detection("tie", (300, 200, 340, 300), 0.70)],
        "college_logo_badge": [Detection("college_logo_badge", (350, 210, 390, 240), 0.60)],
        "department_year_badge": [Detection("department_year_badge", (240, 230, 270, 255), 0.60)],
        "uniform_pants": [Detection("uniform_pants", (230, 320, 420, 470), 0.80)],
        "black_shoes": [Detection("black_shoes", (240, 450, 300, 478), 0.60),
                        Detection("black_shoes", (330, 450, 390, 478), 0.65)],
    }
    groups.update(overrides)
    return groups


HANGING = {
    "uniform_shirt": [Detection("uniform_shirt", (20, 120, 160, 260), 0.90)],
    "tie": [Detection("tie", (70, 150, 100, 250), 0.70)],
    "college_logo_badge": [Detection("college_logo_badge", (90, 170, 120, 195), 0.60)],
    "black_shoes": [Detection("black_shoes", (60, 20, 110, 60), 0.55)],
}


def test_clothing_on_the_student_counts_as_worn():
    worn, detached = associate_worn(dressed(), 640, 480, STUDENT_FACE)
    assert set(worn) == set(UNIFORM_CLASSES)
    assert detached == []


def test_a_tie_held_up_in_a_hand_is_not_worn():
    groups = dressed(tie=[Detection("tie", (470, 150, 520, 330), 0.70)])
    worn, detached = associate_worn(groups, 640, 480, STUDENT_FACE)
    assert "tie" not in worn
    assert [item.name for item in detached] == ["tie"]
    assert detached[0].worn is False


def test_shoes_held_up_at_chest_height_are_not_worn():
    groups = dressed(black_shoes=[Detection("black_shoes", (250, 240, 320, 300), 0.60)])
    worn, detached = associate_worn(groups, 640, 480, STUDENT_FACE)
    assert "black_shoes" not in worn
    assert [item.name for item in detached] == ["black_shoes"]


def test_a_uniform_on_a_hanger_is_not_worn_by_the_person_beside_it():
    """The shirtless student and the spare uniform hanging at the side of the room."""
    worn, detached = associate_worn(HANGING, 640, 480, STUDENT_FACE)
    assert worn == {}
    assert {item.name for item in detached} == set(HANGING)


def test_two_shoe_boxes_are_two_feet_and_not_one_pair_worn_one_left_behind():
    worn, detached = associate_worn(dressed(), 640, 480, STUDENT_FACE)
    assert worn["black_shoes"].score == 0.65
    assert detached == []


def test_without_a_face_the_frame_is_graded_from_the_clothing_alone():
    worn, detached = associate_worn(dressed(), 640, 480, None)
    assert set(worn) == set(UNIFORM_CLASSES)
    # Even with nobody to hang the clothes off, a shoe above the shirt cannot be worn.
    worn, detached = associate_worn(HANGING, 640, 480, None)
    assert set(worn) == {"uniform_shirt", "tie", "college_logo_badge"}
    assert [item.name for item in detached] == ["black_shoes"]


def test_the_anchor_face_is_the_student_who_matched():
    faces = [face(box=(10, 10, 90, 90), seed=8), face(box=(200, 200, 290, 290), seed=1)]
    entries = [{"state": "unknown"}, {"state": "matched"}]
    assert anchor_face_box(faces, entries) == (200, 200, 290, 290)


def test_the_biggest_face_in_shot_is_the_anchor_when_nobody_matched():
    faces = [face(box=(10, 10, 90, 90), seed=8), face(box=(200, 200, 290, 290), seed=9)]
    assert anchor_face_box(faces, [{}, {}]) == (200, 200, 290, 290)
    assert anchor_face_box([], []) is None


class _Row:
    def __init__(self, box):
        self._box = box

    def tolist(self):
        return list(self._box)


class _Box:
    """One ultralytics box: class and score lookups plus an xyxy row."""

    def __init__(self, index: int, score: float, box):
        self.cls = [index]
        self.conf = [score]
        self.xyxy = [_Row(box)]


class _Frame:
    def __init__(self, boxes):
        self.boxes = boxes


class _StubModel:
    NAMES = {index: name for index, name in enumerate(UNIFORM_CLASSES)}

    def __init__(self, groups):
        self._groups = groups

    def predict(self, **kwargs):
        classes = {name: index for index, name in self.NAMES.items()}
        boxes = [_Box(classes[item.name], item.score, item.box)
                 for items in self._groups.values() for item in items]
        return [_Frame(boxes)]


def stub_detector(groups, monkeypatch) -> UniformDetector:
    """The real detector with a fake model, so association can be tested end to end."""
    monkeypatch.setattr(config, "UNIFORM_COLOUR_CHECK", False)
    detector = UniformDetector()
    detector._model = _StubModel(groups)
    detector._names = dict(_StubModel.NAMES)
    detector._error = ""
    return detector


def test_a_frame_is_graded_on_the_student_only(monkeypatch):
    groups = dressed(tie=[Detection("tie", (470, 150, 520, 330), 0.70)])
    result = stub_detector(groups, monkeypatch).detect(jpeg().read(), face_box=STUDENT_FACE)
    assert result.statuses["tie"] == "not_detected"
    assert result.overall_status == "partial"
    assert result.not_worn == ["Tie"]
    assert "in the room but not worn: Tie" in result.reason

    payload = result.as_payload()
    assert [item["class"] for item in payload["unworn"]] == ["tie"]
    assert payload["unworn"][0]["worn"] is False
    assert payload["unworn"][0]["color"] == [150, 150, 150]
    assert "tie" not in {item["class"] for item in payload["items"]}
    assert "Tie" not in payload["missing"]


def test_a_hanger_uniform_never_marks_the_frame_complete(monkeypatch):
    result = stub_detector(HANGING, monkeypatch).detect(jpeg().read(), face_box=STUDENT_FACE)
    assert result.overall_status == "not_detected"
    assert result.coverage == "upper_body"
    assert result.not_worn == ["Black shoes", "College logo badge", "Tie", "Uniform shirt"]
    assert len(result.as_payload()["unworn"]) == 4


def test_the_uniform_pass_is_anchored_on_the_face_in_frame(admin, enrolled_student, pipeline):
    admin.post("/api/recognition/recognize?uniform=true", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    assert pipeline.uniform.face_box == (200, 100, 320, 300)


def test_uniform_payload_carries_normalised_boxes_and_rgb_colours():
    result = UniformResult(model_version="m.pt", image_size=(640, 480),
                           statuses={name: "present" for name in UNIFORM_CLASSES},
                           detections=[Detection("uniform_shirt", (0, 0, 320, 480), 0.77)],
                           coverage="full_body")
    item = result.as_payload()["items"][0]
    assert item["normalized"] == [0.0, 0.0, 0.5, 1.0]
    assert item["label"] == "Uniform shirt"
    assert item["color"] == [255, 163, 52]


def test_uniform_check_endpoint_returns_boxes_and_evidence(admin, pipeline):
    response = admin.post("/api/uniform/check", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    payload = response.json()
    assert payload["overall_status"] == "partial"
    assert [item["class"] for item in payload["items"]] == ["uniform_shirt", "uniform_pants"]
    assert "annotated_base64" in payload


def test_attendance_creates_a_uniform_record(admin, enrolled_student, pipeline):
    admin.post("/api/recognition/recognize?uniform=true", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    rows = admin.get("/api/uniform-records").json()
    assert len(rows) == 1
    assert rows[0]["uniform_shirt_status"] == "present"
    assert rows[0]["coverage"] == "three_quarter"
    assert rows[0]["overall_status"] == "partial"


def test_a_wrong_colour_item_is_reported_as_a_violation(admin, pipeline):
    pipeline.uniform.wrong_colour = True
    payload = admin.post("/api/uniform/check", files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    assert payload["overall_status"] == "colour_violation"
    assert payload["statuses"]["uniform_shirt"] == "wrong_colour"
    assert payload["colour_issues"] == ["Uniform shirt is black, expected blue"]
    shirt = next(item for item in payload["items"] if item["class"] == "uniform_shirt")
    assert shirt["colour_ok"] is False and shirt["expected_colour"] == "blue"


def test_a_violation_is_stored_with_its_reason(admin, enrolled_student, pipeline):
    pipeline.uniform.wrong_colour = True
    admin.post("/api/recognition/recognize?uniform=true", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    row = admin.get("/api/uniform-records").json()[0]
    assert row["uniform_shirt_status"] == "wrong_colour"
    assert "Uniform shirt is black, expected blue" in row["failure_reason"]


def test_uniform_record_is_updated_not_duplicated(admin, enrolled_student, pipeline):
    url = "/api/recognition/recognize?uniform=true"
    admin.post(url, files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    pipeline.uniform.available = False
    admin.post(url, files={"image": ("g.jpg", jpeg(20), "image/jpeg")})
    rows = admin.get("/api/uniform-records").json()
    assert len(rows) == 1


# ------------------------------------------------------------------- settings
def test_settings_round_trip_and_threshold_limits(admin):
    settings = admin.get("/api/settings").json()
    assert settings["engine"] == config.EMBEDDING_VERSION
    assert settings["threshold_range"] == [config.FACE_MATCH_MIN, config.FACE_MATCH_MAX]

    assert admin.put("/api/settings", json={"recognition_threshold": 0.62,
                                            "session_minutes": 30}).status_code == 200
    assert admin.get("/api/settings").json()["recognition_threshold"] == 0.62
    assert admin.put("/api/settings", json={"recognition_threshold": 0.9,
                                            "session_minutes": 30}).status_code == 422
    assert admin.put("/api/settings", json={"recognition_threshold": 0.5,
                                            "session_minutes": 5}).status_code == 422


def test_match_threshold_comes_from_settings(admin, pipeline):
    admin.put("/api/settings", json={"recognition_threshold": 0.66, "session_minutes": 60})
    assert pipeline.threshold() == 0.66
    admin.put("/api/settings", json={"recognition_threshold": 5.0, "session_minutes": 60})
    assert pipeline.threshold() == 0.66  # rejected by validation, stays unchanged


def test_uniform_settings_toggle(admin):
    assert admin.put("/api/uniform/settings",
                     json={"evidence_enabled": True, "live_uniform_enabled": False}).status_code == 200
    settings = admin.get("/api/settings").json()
    assert settings["uniform_evidence_enabled"] is True
    assert settings["live_uniform_enabled"] is False


def test_evidence_is_written_when_enabled(admin, enrolled_student, pipeline, monkeypatch, tmp_path):
    from app import evidence

    monkeypatch.setattr(config, "EVIDENCE_DIR", tmp_path)
    admin.put("/api/uniform/settings", json={"evidence_enabled": True, "live_uniform_enabled": True})
    admin.post("/api/recognition/recognize?uniform=true", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    record = admin.get("/api/uniform-records").json()[0]
    assert record["evidence_image_path"].startswith("evidence/")
    photo = evidence.read(DATABASE, record["evidence_image_path"])
    assert photo is not None and photo[:3] == b"\xff\xd8\xff"
    served = admin.get(f"/{record['evidence_image_path']}")
    assert served.status_code == 200 and served.content == photo
    assert served.headers["content-type"] == "image/jpeg"
    assert list(tmp_path.glob("*.jpg")) == []  # the folder holds no student pictures any more


def test_a_stored_photo_is_not_readable_out_of_the_database_file(admin, enrolled_student,
                                                                 pipeline, monkeypatch, tmp_path):
    """The whole point of the move: opening the .db in any editor must not show a face."""
    from app import evidence

    monkeypatch.setattr(config, "EVIDENCE_DIR", tmp_path)
    admin.put("/api/uniform/settings", json={"evidence_enabled": True, "live_uniform_enabled": True})
    admin.post("/api/recognition/recognize?uniform=true", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    photo = evidence.read(DATABASE, admin.get("/api/uniform-records").json()[0]["evidence_image_path"])
    assert photo and photo[:3] == b"\xff\xd8\xff"
    raw = DATABASE.one("SELECT image FROM evidence_images")["image"]
    assert bytes(raw)[:3] != b"\xff\xd8\xff"
    assert photo not in DATABASE.path.read_bytes()


def test_two_scans_of_one_student_keep_one_photo(admin, enrolled_student, pipeline, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "EVIDENCE_DIR", tmp_path)
    admin.put("/api/uniform/settings", json={"evidence_enabled": True, "live_uniform_enabled": True})
    for _ in range(2):
        admin.post("/api/recognition/recognize?uniform=true", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    assert DATABASE.one("SELECT COUNT(*) AS n FROM evidence_images")["n"] == 1


def test_deleting_evidence_forgets_photos_and_clears_the_column(admin, enrolled_student,
                                                                pipeline, monkeypatch, tmp_path):
    from app import evidence

    monkeypatch.setattr(config, "EVIDENCE_DIR", tmp_path)
    admin.put("/api/uniform/settings", json={"evidence_enabled": True, "live_uniform_enabled": True})
    admin.post("/api/recognition/recognize?uniform=true", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    assert admin.delete("/api/uniform/evidence").json()["removed"] == 1
    assert DATABASE.one("SELECT COUNT(*) AS n FROM evidence_images")["n"] == 0
    assert admin.get("/api/uniform-records").json()[0]["evidence_image_path"] is None
    assert admin.get("/api/uniform-records").status_code == 200


def test_photos_of_an_older_install_are_lifted_into_the_database(tmp_path):
    from app import evidence

    database = Database(tmp_path / "old.db")
    name = "20261016T000000_7.jpg"
    folder = tmp_path / "evidence"
    folder.mkdir()
    payload = b"\xff\xd8\xffevidence"
    (folder / name).write_bytes(payload)
    database.execute("INSERT INTO students(id, student_id, full_name, department) "
                     "VALUES (7, 'R7', 'Old Record', 'cse')")
    database.execute(
        "INSERT INTO uniform_records(student_id, uniform_shirt_status, uniform_pants_status, "
        "black_shoes_status, tie_status, college_logo_badge_status, department_year_badge_status, "
        "overall_status, evidence_image_path, event_time) "
        "VALUES (7, 'present', 'present', 'present', 'present', 'present', 'present', "
        "'compliant', ?, '2026-10-16T08:00:00+00:00')", (evidence.reference(name),))
    # A photo that belongs to a database nobody has opened yet must be left alone.
    (folder / "20261016T000000_999.jpg").write_bytes(b"other")

    assert evidence.migrate(database, folder) == 1
    assert evidence.read(database, evidence.reference(name)) == payload
    assert database.one("SELECT student_id FROM evidence_images")["student_id"] == 7
    assert not (folder / name).exists()
    assert (folder / "20261016T000000_999.jpg").read_bytes() == b"other"
    assert evidence.migrate(database, folder) == 0


def test_migrate_survives_a_folder_that_is_not_there(tmp_path):
    from app import evidence

    assert evidence.migrate(Database(tmp_path / "clean.db"), tmp_path / "absent") == 0


# ---------------------------------------------------------- attendance export
def test_delete_today_attendance_reports_the_row_count(admin, enrolled_student, pipeline):
    admin.post("/api/recognition/recognize?uniform=false", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    assert len(admin.get("/api/attendance").json()) == 1
    response = admin.delete("/api/attendance/today").json()
    assert response["removed"] == 1
    assert admin.get("/api/attendance").json() == []


def test_attendance_csv_export(admin, enrolled_student, pipeline):
    admin.post("/api/recognition/recognize?uniform=false", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    response = admin.get("/api/export/attendance.csv", params={"tz_offset": -330})
    assert response.headers["content-type"].startswith("text/csv")
    text = response.text
    assert text.startswith("\ufeff")
    lines = text.lstrip("\ufeff").splitlines()
    assert lines[0].endswith("- Attendance register")
    assert lines[2].startswith("Records: 1")
    assert lines[4] == ""  # a blank line keeps the preamble out of the table
    assert lines[5] == "Date,Time,Student ID,Full name,Department,E-mail on file," \
                       "Register status,Uniform verdict,Match confidence (%)"
    assert "CSE-001" in text
    # The student's own day and clock time, not the UTC instant the database keeps.
    marked = admin.get("/api/attendance").json()[0]
    local = reports.moment(marked["first_seen_at"]).astimezone(timezone(timedelta(minutes=330)))
    assert lines[6].startswith(local.strftime("%Y-%m-%d,%H:%M:%S,") + "CSE-001,")


def test_attendance_workbook_export(admin, enrolled_student, pipeline):
    admin.post("/api/recognition/recognize?uniform=false", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    response = admin.get("/api/export/attendance.xlsx", params={"tz_offset": -330})
    assert response.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    assert response.headers["content-disposition"].endswith('.xlsx"')
    with zipfile.ZipFile(io.BytesIO(response.content)) as book:
        sheet = book.read("xl/worksheets/sheet1.xml").decode("utf-8")
    assert "Attendance register" in sheet and "CSE-001" in sheet
    assert 'state="frozen"' in sheet and "<autoFilter" in sheet


def test_uniform_csv_export(admin, enrolled_student, pipeline):
    admin.post("/api/recognition/recognize?uniform=true", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    text = admin.get("/api/export/uniform.csv").text
    lines = text.lstrip("\ufeff").splitlines()
    assert lines[0].endswith("- Uniform compliance")
    assert lines[5].split(",")[:5] == ["Date", "Time", "Student ID", "Full name", "Department"]
    assert "Uniform shirt" in lines[5] and "Colours read" in lines[5]
    assert "CSE-001" in text
    assert "Not seen" in text or "Worn" in text


def test_unknown_recognitions_are_logged(admin, pipeline):
    pipeline.engine.detected = [face(seed=9)]
    admin.post("/api/recognition/recognize?uniform=false", files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    events = [dict(row) for row in DATABASE.all("SELECT result, detail FROM recognition_events")]
    assert events and events[0]["result"] == "unknown"


def test_audit_log_records_management_actions(admin, student):
    assert "student_created" in [row["action"] for row in admin.get("/api/audit").json()["rows"]]
    admin.delete(f"/api/students/{student}")
    assert "student_archived" in [row["action"] for row in admin.get("/api/audit").json()["rows"]]


# ---------------------------------------------------------------- status pages
def test_status_is_offline_and_names_both_engines(client):
    payload = client.get("/api/status").json()
    assert payload["offline"] is True
    assert payload["engines"]["face"] == config.EMBEDDING_VERSION
    assert set(payload) >= {"recognition_available", "uniform_available", "live_uniform_enabled"}


def test_diagnostics_reports_models_and_recommendations(admin):
    report = admin.get("/api/diagnostics").json()
    assert report["ml_modules"]["cv2"] is True
    assert report["models"]["yunet"]["ok"] is True
    assert isinstance(report["recommendations"], list)
    assert "engine" in report


def test_management_endpoints_refuse_anonymous_callers(client):
    """Everything that can read files, run inference, or leak paths needs a session.

    The kiosk camera endpoints (/ws/live, /api/recognition/recognize) stay open on
    purpose: the attendance station is used without signing in.
    """
    for method, url in (("get", "/api/diagnostics"), ("delete", "/api/uniform/evidence"),
                        ("get", "/api/students"), ("get", "/api/export/uniform.csv"),
                        ("get", "/evidence/20261016T000000_1.jpg")):
        assert getattr(client, method)(url).status_code == 401, url
    for url in ("/api/vision/preview", "/api/uniform/check"):
        response = client.post(url, files={"image": ("f.jpg", io.BytesIO(b"x"), "image/jpeg")})
        assert response.status_code == 401, url


def test_repair_recreates_missing_folders(admin, tmp_path):
    report = admin.post("/api/diagnostics/repair")
    assert report.status_code == 200
    assert "verified database schema, settings, and encryption key" in report.json()["repaired"]


def test_pages_and_static_assets_are_served(client):
    for path in ("/", "/login", "/dashboard"):
        response = client.get(path)
        assert response.status_code == 200
        assert "/static/logo.png" in response.text  # every page carries the brand mark
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    logo = client.get("/static/logo.png")
    assert logo.status_code == 200 and logo.headers["content-type"] == "image/png"


def test_oversized_upload_is_refused(admin):
    response = admin.post("/api/recognition/recognize",
                          files={"image": ("big.jpg", io.BytesIO(b"0" * (13 * 1024 * 1024)), "image/jpeg")})
    assert response.status_code == 413


def test_corrupt_image_is_rejected(admin, pipeline):
    response = admin.post("/api/vision/preview",
                          files={"image": ("f.jpg", io.BytesIO(b"not-an-image"), "image/jpeg")})
    assert response.status_code == 422
    assert "decoded" in response.json()["detail"]


# -------------------------------------------------------------- database layer
LEGACY_SCHEMA = """
CREATE TABLE admins (id INTEGER PRIMARY KEY, username TEXT UNIQUE, password_hash TEXT,
                     must_change_password INTEGER DEFAULT 0, created_at TEXT);
CREATE TABLE sessions (token_hash TEXT PRIMARY KEY, admin_id INTEGER, expires_at TEXT, created_at TEXT);
CREATE TABLE students (id INTEGER PRIMARY KEY, student_id TEXT UNIQUE, full_name TEXT,
                       department TEXT, email TEXT, embedding_json TEXT, enrollment_samples_json TEXT,
                       enrolled_at TEXT, active INTEGER DEFAULT 1, created_at TEXT);
CREATE TABLE attendance (id INTEGER PRIMARY KEY, student_id INTEGER, attendance_date TEXT,
                         first_seen_at TEXT, confidence REAL, UNIQUE(student_id, attendance_date));
CREATE TABLE recognition_events (id INTEGER PRIMARY KEY, event_time TEXT, result TEXT,
                                 student_id INTEGER, confidence REAL, detail TEXT);
CREATE TABLE uniform_records (id INTEGER PRIMARY KEY, event_time TEXT, student_id INTEGER,
    uniform_shirt_status TEXT, uniform_pants_status TEXT, black_shoes_status TEXT, tie_status TEXT,
    college_logo_badge_status TEXT, department_year_badge_status TEXT, overall_status TEXT,
    failure_reason TEXT, confidence_json TEXT, evidence_image_path TEXT, model_version TEXT);
CREATE TABLE audit_logs (id INTEGER PRIMARY KEY, event_time TEXT, actor TEXT, action TEXT, detail TEXT);
CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT);
"""


def build_legacy_database(path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.executescript(LEGACY_SCHEMA)
    return conn


def insert_uniform_row(conn, event_time: str, student_pk: int) -> None:
    conn.execute(
        "INSERT INTO uniform_records(event_time, student_id, uniform_shirt_status, uniform_pants_status, "
        "black_shoes_status, tie_status, college_logo_badge_status, department_year_badge_status, "
        "overall_status) VALUES (?, ?, 'present', 'present', 'present', 'present', 'present', 'present', "
        "'complete')", (event_time, student_pk))


def test_legacy_database_is_migrated_in_place(tmp_path):
    path = tmp_path / "legacy.db"
    conn = build_legacy_database(path)
    conn.executescript(
        """
        INSERT INTO settings VALUES ('recognition_threshold', '0.12');
        INSERT INTO students (id, student_id, full_name, embedding_json, enrollment_samples_json, active)
            VALUES (1, 'OLD-1', 'Old Student', '[0.1, 0.2]', '{}', 1);
        """
    )
    conn.commit()
    conn.close()

    database = Database(path)
    row = database.one("SELECT * FROM students WHERE id=1")
    assert row["embedding_version"] == config.LEGACY_EMBEDDING_VERSION
    assert row["pose_count"] == 0
    # 0.12 was a dlib distance; outside the similarity band, so it resets.
    assert database.setting("recognition_threshold") == str(config.FACE_MATCH_THRESHOLD)
    assert database.decrypt_text(row["embedding_json"]) == "[0.1, 0.2]"
    assert row["embedding_json"].startswith("gAAAAA")


def test_duplicate_uniform_rows_are_collapsed_on_open(tmp_path):
    path = tmp_path / "duplicates.db"
    conn = build_legacy_database(path)
    conn.execute("INSERT INTO students(id, student_id, full_name) VALUES (1, 'D-1', 'Dup Student')")
    insert_uniform_row(conn, "2026-01-01 08:00:00", 1)
    insert_uniform_row(conn, "2026-01-01 08:01:00", 1)
    insert_uniform_row(conn, "2026-01-02 08:00:00", 1)
    conn.commit()
    conn.close()

    database = Database(path)
    assert database.one("SELECT COUNT(*) AS total FROM uniform_records")["total"] == 2
    assert database.one("SELECT event_time FROM uniform_records WHERE date(event_time)='2026-01-01'")[
        "event_time"] == "2026-01-01 08:01:00"  # the newest frame of the day wins

    with pytest.raises(sqlite3.IntegrityError):
        with database.connection() as conn:
            insert_uniform_row(conn, "2026-01-01 09:00:00", 1)


def test_encryption_round_trip(tmp_path):
    database = Database(tmp_path / "crypto.db")
    token = database.encrypt_text("secret-embedding")
    assert token != "secret-embedding"
    assert database.decrypt_text(token) == "secret-embedding"
    assert database.decrypt_text("legacy plaintext") == "legacy plaintext"


# ------------------------------------------------- database chosen at sign-in
BRANCH_PASSWORD = "Branch-Password-2026"


@pytest.fixture
def branch_database(tmp_path, monkeypatch):
    """A second database in an isolated data folder, with global state restored afterwards."""
    from app import main

    folder = tmp_path / "databases"
    folder.mkdir(parents=True)
    monkeypatch.setattr(config, "DATABASES_DIR", folder)
    monkeypatch.setattr(config, "ACTIVE_DATABASE_FILE", folder / "active_database.json")

    branch = Database(folder / "branch.db")
    branch.execute("INSERT INTO admins(username, password_hash) VALUES ('admin', ?)",
                   (hash_password(BRANCH_PASSWORD),))
    branch.execute("INSERT INTO students(student_id, full_name) VALUES ('BIO-77', 'Branch Student')")

    saved = (main.DATABASE, main.PIPELINE.database, main.PIPELINE.gallery)
    yield folder
    main.DATABASE, main.PIPELINE.database, main.PIPELINE.gallery = saved


def test_database_list_is_public_so_the_login_page_can_offer_a_choice(client, branch_database):
    response = client.get("/api/data/databases/public")
    assert response.status_code == 200
    body = response.json()
    assert "branch" in [item["name"] for item in body["files"]]
    assert set(body["files"][0]) == {"name", "filename"}


def test_signing_in_with_a_database_password_activates_that_database(client, branch_database):
    from app import main

    response = client.post("/api/auth/login", json={"username": "admin", "password": BRANCH_PASSWORD,
                                                    "database": "branch"})
    assert response.status_code == 200
    assert response.json()["database"] == "branch.db"
    assert main.DATABASE.path.name == "branch.db"
    assert client.get("/api/auth/me").json()["database"] == "branch.db"
    names = [row["student_id"] for row in client.get("/api/students").json()]
    assert names == ["BIO-77"]


def test_a_dot_db_suffix_and_the_active_database_are_both_accepted(client, branch_database):
    assert client.post("/api/auth/login", json={"username": "admin", "password": BRANCH_PASSWORD,
                                                "database": "branch.db"}).status_code == 200


def test_a_wrong_password_does_not_switch_the_active_database(client, branch_database):
    from app import main

    before = main.DATABASE.path
    response = client.post("/api/auth/login", json={"username": "admin", "password": "Not-The-Password-1",
                                                    "database": "branch"})
    assert response.status_code == 401
    assert main.DATABASE.path == before
    assert client.get("/api/auth/me").status_code == 401


def test_a_rejected_sign_in_is_audited_inside_the_database_it_targeted(client, branch_database):
    client.post("/api/auth/login", json={"username": "admin", "password": "Not-The-Password-1",
                                         "database": "branch"})
    branch = Database(branch_database / "branch.db")
    row = branch.one("SELECT actor, action, detail FROM audit_logs ORDER BY id DESC LIMIT 1")
    assert row["action"] == "login_failed"
    assert row["detail"] == "database=branch.db"
    assert DATABASE.one("SELECT COUNT(*) AS total FROM audit_logs WHERE action='login_failed'")["total"] == 0


def test_an_unknown_database_file_is_reported_as_missing(client, branch_database):
    response = client.post("/api/auth/login", json={"username": "admin", "password": BRANCH_PASSWORD,
                                                    "database": "does-not-exist"})
    assert response.status_code == 404


@pytest.mark.parametrize("name", ["../../etc/passwd", "..\\..\\secret", "a.b", "branch/other", "branch.db.bak"])
def test_a_database_name_cannot_escape_the_data_folder(client, branch_database, name):
    from app import main

    before = main.DATABASE.path
    response = client.post("/api/auth/login", json={"username": "admin", "password": BRANCH_PASSWORD,
                                                    "database": name})
    assert response.status_code in (400, 422)
    assert main.DATABASE.path == before


def test_an_empty_database_choice_signs_in_against_the_active_database(client, branch_database):
    from app import main

    before = main.DATABASE.path
    assert client.post("/api/auth/login", json={"username": "admin", "password": PASSWORD,
                                                "database": ""}).status_code == 200
    assert main.DATABASE.path == before


def test_a_successful_switch_is_recorded_in_the_audit_log(client, branch_database):
    client.post("/api/auth/login", json={"username": "admin", "password": BRANCH_PASSWORD, "database": "branch"})
    actions = [row["action"] for row in
               Database(branch_database / "branch.db").all("SELECT action FROM audit_logs ORDER BY id")]
    assert actions == ["database_selected", "login"]


# ------------------------------------------------------ database added from a file
def readable_branch(branch_database) -> bytes:
    """The whole of a branch database as one file, the way a messenger would hand it over."""
    source = branch_database / "branch.db"
    with sqlite3.connect(source) as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return source.read_bytes()


def test_a_forwarded_database_can_be_added_and_opened(admin, branch_database):
    from app import main

    payload = readable_branch(branch_database)
    response = admin.post("/api/data/databases/import",
                          files={"file": ("Branch Records (2).db", payload, "application/octet-stream")})
    assert response.status_code == 200, response.text
    body = response.json()
    # The name a chat application writes is cleaned enough to be a file this app owns.
    assert body["name"] == "Branch-Records-2" and body["active"] == "Branch-Records-2.db"
    assert body["size"] == len(payload)
    assert main.DATABASE.path.name == "Branch-Records-2.db"
    assert not list(branch_database.glob(".importing*"))  # the staging file and its sidecars are gone
    # Switching drops the old session, so the console signs into the records it now holds.
    assert admin.post("/api/auth/login", json={"username": "admin", "password": BRANCH_PASSWORD,
                                               "database": "Branch-Records-2"}).status_code == 200
    assert [row["student_id"] for row in admin.get("/api/students").json()] == ["BIO-77"]
    actions = [row["action"] for row in
               Database(main.DATABASE.path).all("SELECT action FROM audit_logs ORDER BY id")]
    assert actions[0] == "database_imported" and "login" in actions


def test_a_file_that_is_not_a_database_is_refused_and_leaves_nothing_behind(admin, branch_database):
    from app import main

    before = main.DATABASE.path
    response = admin.post("/api/data/databases/import",
                          files={"file": ("attendance.db", b"not a database at all", "application/octet-stream")})
    assert response.status_code == 422
    assert "not a database" in response.json()["detail"]
    assert main.DATABASE.path == before
    # Only the database that was already there - no staged upload left behind to tempt
    # the login page's picker, and no write-ahead sidecars of one either.
    assert not list(branch_database.glob(".importing*"))
    assert sorted(path.name for path in branch_database.iterdir() if path.suffix == ".db") == ["branch.db"]


def test_a_sqlite_file_from_another_program_is_named_as_the_problem(admin, branch_database, tmp_path):
    foreign = tmp_path / "notes.db"
    with sqlite3.connect(foreign) as connection:
        connection.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)")
    response = admin.post("/api/data/databases/import",
                          files={"file": ("notes.db", foreign.read_bytes(), "application/octet-stream")})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "SQLite file" in detail and "students" in detail and "admins" in detail


def test_an_import_cannot_write_outside_the_data_folder(admin, branch_database):
    from app import main

    payload = readable_branch(branch_database)
    response = admin.post("/api/data/databases/import",
                          files={"file": ("..\\..\\windows\\system32\\evil.db", payload,
                                          "application/octet-stream")})
    assert response.status_code == 200
    stored = main.DATABASE.path
    assert stored.parent == branch_database and stored.name.endswith("evil.db")
    assert not any(character in stored.name for character in "/\\") and ".." not in stored.name


def test_a_name_already_in_the_folder_is_not_overwritten(admin, branch_database):
    payload = readable_branch(branch_database)
    response = admin.post("/api/data/databases/import",
                          files={"file": ("branch.db", payload, "application/octet-stream")})
    assert response.status_code == 409
    assert "branch" in response.json()["detail"].lower()
    assert (branch_database / "branch.db").read_bytes() == payload


# ------------------------------------------------- the way back in, before sign-in
"""Losing the password of the database that is open locks that file, not the system.
These cover the two escapes offered on the login page to somebody who is not signed
in: start an empty database, or add a previous one that is still on the computer."""


def test_a_new_database_can_be_started_from_the_login_page(client, branch_database):
    from app import main

    response = client.post("/api/auth/databases", json={"name": "term-2"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["name"] == "term-2" and body["active"] == "term-2.db"
    assert main.DATABASE.path == branch_database / "term-2.db"
    assert [row["action"] for row in main.DATABASE.all(
        "SELECT action FROM audit_logs ORDER BY id")] == ["database_created"]
    # The password it hands back is the one the file now answers to.
    assert client.post("/api/auth/login", json={"username": "admin",
                                                "password": body["password"],
                                                "database": "term-2"}).status_code == 200
    note = (branch_database / "initial-admin-password.txt").read_text(encoding="utf-8")
    assert body["password"] in note and "admin" in note


def test_creating_a_database_before_sign_in_does_not_open_a_session(client, branch_database):
    assert client.post("/api/auth/databases", json={"name": "term-2"}).status_code == 200
    assert client.get("/api/auth/me").status_code == 401
    # The dashboard's own database tools stay behind the login.
    assert client.get("/api/data/databases").status_code == 401


def test_a_second_new_database_does_not_erase_the_note_of_the_first(client, branch_database, monkeypatch):
    """The note is the only place a forgotten initial password can be looked up."""
    monkeypatch.delenv("FRS_ADMIN_PASSWORD", raising=False)  # so each file gets its own password
    first = client.post("/api/auth/databases", json={"name": "term-1"}).json()
    shared = branch_database / "initial-admin-password.txt"
    saved = shared.read_text(encoding="utf-8")
    assert first["password"] in saved

    second = client.post("/api/auth/databases", json={"name": "term-2"}).json()
    assert second["password"] != first["password"]
    assert shared.read_text(encoding="utf-8") == saved
    assert second["password"] in (branch_database / "term-2-initial-admin-password.txt")\
        .read_text(encoding="utf-8")


def test_a_name_already_used_by_a_database_is_refused_before_sign_in(client, branch_database):
    from app import main

    before = main.DATABASE.path
    assert client.post("/api/auth/databases", json={"name": "branch"}).status_code == 409
    assert main.DATABASE.path == before  # the open file is not switched by a refusal


def test_a_created_database_appears_in_the_login_picker(client, branch_database):
    client.post("/api/auth/databases", json={"name": "term-2"})
    listing = client.get("/api/data/databases/public").json()
    assert "term-2" in [item["name"] for item in listing["files"]]
    assert listing["active"] == "term-2.db"



def test_the_login_page_stops_at_a_sane_number_of_databases(client, branch_database, monkeypatch):
    from app import main

    monkeypatch.setattr(main, "DATABASES_KEPT", 1)  # branch.db is already the one it holds
    response = client.post("/api/auth/databases", json={"name": "term-2"})
    assert response.status_code == 422
    assert "Delete one" in response.json()["detail"]


def test_a_forwarded_database_is_added_without_opening_it(client, branch_database):
    from app import main

    before = main.DATABASE.path
    payload = readable_branch(branch_database)
    response = client.post("/api/auth/databases/import",
                           files={"file": ("branch (1).db", payload, "application/octet-stream")})
    assert response.status_code == 200, response.text
    body = response.json()
    # An added file changes nothing until its own password is typed.
    assert "active" not in body and body["filename"] == "branch-1.db"
    assert main.DATABASE.path == before
    added = branch_database / "branch-1.db"
    assert added.read_bytes() == payload
    assert not list(branch_database.glob(".importing*"))
    assert body["size_display"].endswith(("KB", "MB"))

    assert client.post("/api/auth/login", json={"username": "admin",
                                                "password": BRANCH_PASSWORD,
                                                "database": "branch-1"}).status_code == 200
    assert [row["student_id"] for row in client.get("/api/students").json()] == ["BIO-77"]


def test_a_damaged_file_brought_to_the_login_page_is_refused(client, branch_database):
    from app import main

    before = main.DATABASE.path
    response = client.post("/api/auth/databases/import",
                           files={"file": ("records.db", b"not a database at all",
                                           "application/octet-stream")})
    assert response.status_code == 422
    assert main.DATABASE.path == before
    assert sorted(path.name for path in branch_database.iterdir() if path.suffix == ".db") == ["branch.db"]


# ------------------------------------------------------------- warm-up safety
class BrokenTorchModel:
    """Stands in for YOLO when torch's own imports are damaged."""

    def predict(self, *args, **kwargs):
        raise ImportError("cannot import name 'NP_SUPPORTED_MODULES' from 'torch._dynamo.utils'")


def test_uniform_warm_up_swallows_a_broken_torch_stack():
    """A broken torch/torchvision pair must not stop start-up or the repair endpoint.

    The dummy warm-up pass pulls in torchvision, which fails outright when the
    local numpy install is damaged; real frames still go through detect().
    """
    from app.uniform import UniformDetector

    detector = UniformDetector(config.UNIFORM_MODEL)
    detector._model = BrokenTorchModel()
    detector.warmup()
    assert detector.available is True


class NoCppRuntime(types.ModuleType):
    """Stands in for `ultralytics` on a Windows laptop with no Visual C++ runtime.

    Importing torch there does not raise ImportError - it dies inside c10.dll with
    WinError 126, which is what a handed-out release really hits.
    """

    def __getattr__(self, name):
        raise OSError('[WinError 126] The specified module could not be found. '
                      'Error loading "torch\\lib\\c10.dll" or one of its dependencies.')


def test_a_laptop_without_the_c_runtime_is_told_the_reason(monkeypatch):
    """"WinError 126" means nothing to an operator; the name of the fix does.

    This is the first thing a clean laptop meets, so the engine status has to say
    which runtime is missing and where to get it instead of quoting a DLL.
    """
    monkeypatch.setitem(sys.modules, "ultralytics", NoCppRuntime("ultralytics"))
    detector = UniformDetector(config.UNIFORM_MODEL)
    detector.load()

    assert detector.available is False
    assert "Visual C++" in detector.error
    assert "vc_redist.x64.exe" in detector.error
    assert "c10.dll" in detector.error


def test_a_dead_uniform_engine_is_not_retried_every_frame(monkeypatch):
    """Retrying a torch import that cannot work would stall the kiosk on every check."""
    monkeypatch.setitem(sys.modules, "ultralytics", NoCppRuntime("ultralytics"))
    detector = UniformDetector(config.UNIFORM_MODEL)
    detector.load()
    first = detector.error

    monkeypatch.setitem(sys.modules, "ultralytics", types.ModuleType("ultralytics"))
    detector.load()
    assert detector.error == first
    assert detector._fatal is True


def test_a_dead_engine_says_why_on_the_console(monkeypatch, caplog):
    """`uniform=False` in a log line sends the operator looking in the wrong place.

    The reason - a missing C++ runtime, a weight that did not copy - is what tells
    them which of the two fixes to read in TROUBLESHOOTING.md.
    """
    from app import main

    class Stub:
        def __init__(self, available, error=""):
            self.available = available
            self.error = error

    monkeypatch.setattr(main.PIPELINE, "warmup", lambda: None)
    monkeypatch.setattr(main, "ENGINE", Stub(True))
    monkeypatch.setattr(main, "UNIFORM", Stub(False, "Windows has no Microsoft Visual C++ runtime"))
    with caplog.at_level(logging.INFO, logger="attendance"):
        main.background_warmup()

    assert "Engines ready: face=True uniform=False" in caplog.text
    assert "Microsoft Visual C++ runtime" in caplog.text


def test_repair_succeeds_while_the_uniform_warm_up_is_broken(admin, monkeypatch):
    from app import main

    main.UNIFORM.load()
    monkeypatch.setattr(main.UNIFORM, "_model", BrokenTorchModel())
    monkeypatch.setattr(main.PIPELINE, "_warmed", False)
    report = admin.post("/api/diagnostics/repair")
    assert report.status_code == 200
    assert "verified database schema, settings, and encryption key" in report.json()["repaired"]

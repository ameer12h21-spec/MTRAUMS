"""Standing too far from the camera used to mean standing outside the system.

YuNet reports a box for a 40 px face, but a 512-d embedding from 40 px is noise, so
the fast pass drops such boxes and the kiosk says "no face" about a student who is
plainly in the frame. The hunt pass keeps them, cuts a square around each, enlarges
it and lifts the contrast before asking again. These tests cover the arithmetic and
the trust rules around that, with the model itself stubbed out.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from app import config, face_engine
from app.face_engine import Face, FaceEngine

from conftest import face, jpeg, vector

WORK = np.zeros((360, 640, 3), dtype=np.uint8)


def engine_with(strict=(), seeds=(), zoomed=(), calls=None):
    """A FaceEngine whose detectors are replaced by three scripted answers."""
    engine = FaceEngine()
    engine._detector = object()
    engine._hunt = object()
    engine._session = object()

    def detect(image, embed=True, min_px=None, detector=None):
        if calls is not None:
            calls.append({"embed": embed, "shape": image.shape[:2], "min_px": min_px,
                          "lenient": detector is engine._hunt})
        if detector is engine._hunt:
            return list(seeds if not embed else zoomed)
        return list(strict)

    engine.detect = detect
    return engine


def test_boxes_are_moved_back_from_the_enlarged_crop_to_the_frame():
    seed = Face((300, 50, 340, 90), 0.7, None, 0.4, origin="hunt")
    # The crop runs from (240, 0) and is blown up 2.4x, so a box that starts 48 px
    # into the crop starts 20 px into the crop in frame terms, which is 260 px in
    # the frame. The face stays small where it always was.
    inside = Face((48, 48, 96, 96), 0.88, np.asarray(vector(1), np.float32), 0.9, origin="hunt")
    engine = engine_with(seeds=[seed], zoomed=[inside])

    found = engine.hunt(WORK)

    assert len(found) == 1
    assert found[0].box == (260, 20, 280, 40)
    assert found[0].origin == "hunt"


def test_the_hunt_only_looks_when_the_fast_pass_saw_nobody(monkeypatch):
    close = face()
    engine = engine_with(strict=[close])
    monkeypatch.setattr(engine, "hunt", lambda image: pytest.fail("must not hunt a matched frame"))
    original, found, _, _ = engine.detect_in_bytes(jpeg().read())

    assert found[0].box == close.box


def test_the_frame_is_searched_again_when_the_fast_pass_finds_nothing(monkeypatch):
    seeds = [Face((300, 50, 340, 90), 0.7, None, 0.4, origin="hunt")]
    engine = engine_with(seeds=seeds)
    monkeypatch.setattr(engine, "_tile_faces", lambda image: [seeds[0]])
    monkeypatch.setattr(engine, "_zoom_face", lambda image, box: None)

    _, found, _, _ = engine.detect_in_bytes(jpeg().read())

    assert [item.origin for item in found] == ["hunt"]


def test_an_empty_room_is_not_searched_twice_in_one_second():
    engine = engine_with()

    assert engine._hunt_due() is True
    assert engine._hunt_due() is False

    engine._last_hunt = time.monotonic() - config.FACE_HUNT_COOLDOWN_MS / 1000.0 - 0.01
    assert engine._hunt_due() is True


def test_a_person_the_last_hunt_found_is_searched_again_straight_away():
    """A far student must keep a live box, not one that reappears once a second."""
    engine = engine_with()
    engine._last_hunt_found = True

    assert engine._hunt_due() is True
    assert engine._hunt_due() is False

    engine._last_hunt = time.monotonic() - config.FACE_HUNT_RETRY_MS / 1000.0 - 0.01
    assert engine._hunt_due() is True


def test_the_wait_after_a_hunt_remembers_whether_it_found_anyone():
    engine = engine_with(seeds=[Face((300, 50, 340, 90), 0.7, None, 0.4, origin="hunt")])
    monkey_face = Face((48, 48, 96, 96), 0.9, np.asarray(vector(1), np.float32), 0.9, origin="hunt")
    engine._zoom_face = lambda image, box: monkey_face
    assert engine.hunt(WORK) and engine._last_hunt_found is True

    empty = engine_with(seeds=[], zoomed=[])
    empty._tile_faces = lambda image: []
    assert empty.hunt(WORK) == [] and empty._last_hunt_found is False


def test_enlarging_a_face_uses_the_pixels_it_arrives_with():
    """The crop is magnified, but quality is measured on the real frame."""
    seed = Face((300, 50, 340, 90), 0.7, None, 0.4, origin="hunt")
    # The fake detector says the face it found is soft; the frame itself is full of
    # detail, so the number that reaches the kiosk must come from the frame.
    soft = Face((48, 48, 96, 96), 0.9, np.asarray(vector(1), np.float32), 0.0, origin="hunt")
    engine = engine_with(seeds=[seed], zoomed=[soft])
    noisy = np.random.default_rng(4).integers(0, 255, (360, 640, 3), dtype=np.uint8)

    found = engine.hunt(noisy)

    assert found[0].quality > 0.0


def test_two_tiles_that_saw_one_face_leave_one_box():
    first = Face((100, 100, 160, 160), 0.9, None, 0.5, origin="hunt")
    same = Face((104, 98, 162, 158), 0.7, None, 0.5, origin="hunt")
    other = Face((400, 40, 460, 100), 0.8, None, 0.5, origin="hunt")

    merged = face_engine._merge([first, same, other])

    assert [item.score for item in merged] == [0.9, 0.8]


# ------------------------------------------------------------- trust at distance
def hunt_face(box=(260, 20, 300, 60)):
    return Face(box, 0.9, np.asarray(vector(1), dtype=np.float32), 0.5, origin="hunt")


def test_a_far_face_is_held_to_a_stricter_score(admin, enrolled_student, pipeline, monkeypatch):
    asked = []
    monkeypatch.setattr("app.pipeline.face_engine.match",
                        lambda embedding, ids, matrix, threshold, **kwargs:
                        asked.append(threshold) or None)
    pipeline.engine.detected = [hunt_face()]

    pipeline.analyze(jpeg().read(), include_uniform=False)

    assert asked[0] == pytest.approx(config.FACE_MATCH_THRESHOLD + config.FACE_HUNT_MARGIN)


def test_a_face_that_walked_up_to_the_camera_keeps_the_normal_bar(admin, enrolled_student, pipeline,
                                                                  monkeypatch):
    asked = []
    monkeypatch.setattr("app.pipeline.face_engine.match",
                        lambda embedding, ids, matrix, threshold, **kwargs:
                        asked.append(threshold) or None)
    pipeline.engine.detected = [face()]

    pipeline.analyze(jpeg().read(), include_uniform=False)

    assert asked[0] == pytest.approx(config.FACE_MATCH_THRESHOLD)


def test_a_far_face_that_did_not_match_is_told_to_step_closer(admin, enrolled_student, pipeline,
                                                              monkeypatch):
    monkeypatch.setattr("app.pipeline.face_engine.match", lambda *args, **kwargs: None)
    pipeline.engine.detected = [hunt_face()]

    result = pipeline.analyze(jpeg().read(), include_uniform=False)

    assert "closer" in result["message"]
    assert result["faces"][0]["origin"] == "hunt"

"""The kiosk session: one student at a time, judged across frames."""

from __future__ import annotations

import pytest

from app import kiosk_session
from app.kiosk_session import KioskSessionManager, Limits
from app.uniform import UNIFORM_CLASSES

ALL_PRESENT = {name: "present" for name in UNIFORM_CLASSES}


def face(row_id: int, name: str = "Ayesha Khan", similarity: float = 0.71) -> dict:
    return {"state": "matched", "match": {"row_id": row_id, "student_id": f"MT{row_id}",
                                          "full_name": name, "similarity": similarity}}


def frame(statuses: dict[str, str], coverage: str = "full_body",
          colour_issues: list[str] | None = None) -> dict:
    items = []
    for index, (name, value) in enumerate(statuses.items()):
        if value == "not_detected":
            continue
        # Every reading carries where the camera had it, as the engine's payload does.
        offset = 0.1 * index
        items.append({"class": name, "label": name, "color": [10, 20, 30],
                      "normalized": [offset, offset, offset + 0.08, offset + 0.08]})
    return {"statuses": statuses, "coverage": coverage,
            "confidence": {item["class"]: 0.8 for item in items},
            "items": items, "not_worn": [], "colour_issues": colour_issues or []}


class Recorder:
    """Stands in for the database, the mailer and the audit log."""

    def __init__(self) -> None:
        self.saved: list = []
        self.mailed: list[int] = []
        self.marked: list[int] = []
        self.events: list[tuple[str, str]] = []

    def manager(self, limits: Limits | None = None) -> KioskSessionManager:
        limits = limits or Limits(seconds=30, hold_seconds=4, reset_seconds=3)

        def mark(row_id: int, similarity: float) -> dict:
            self.marked.append(row_id)
            return {"result": "present", "message": "Attendance recorded.",
                    "student": {"student_id": f"MT{row_id}"}}

        return KioskSessionManager(save=self.saved.append,
                                   mail=lambda row_id: self.mailed.append(row_id) or {"queued": True},
                                   audit=lambda action, detail: self.events.append((action, detail)),
                                   limits=lambda: limits, mark=mark)


def statuses_of(**overrides: str) -> dict[str, str]:
    found = dict(ALL_PRESENT)
    found.update(overrides)
    return found


def wrong_pants_frame() -> dict:
    note = "Uniform trousers is white, expected black"
    return {"statuses": {**ALL_PRESENT, "uniform_pants": "wrong_colour"},
            "coverage": "full_body", "confidence": {}, "not_worn": [], "colour_issues": [note],
            "items": [{"class": "uniform_pants", "label": "Uniform trousers", "note": note,
                       "color": [255, 160, 60], "normalized": [0.2, 0.5, 0.45, 0.9],
                       "colour": {"colour": "white"}, "colour_ok": False,
                       "expected_colour": "black"}]}


def test_a_session_locks_onto_the_student_it_recognised():
    recorder = Recorder()
    manager = recorder.manager()
    first = manager.update([face(1)], frame({"uniform_shirt": "present"}), now=0.0)
    assert first["student"]["row_id"] == 1

    # A second student walks up while the first session is open: the lock holds.
    second = manager.update([face(1), face(2, "Bilal Ahmed")], frame({"tie": "present"}), now=1.0)
    assert second["student"]["row_id"] == 1
    assert manager.locked_row() == 1
    assert recorder.marked == [1], "attendance is written once, when the session opens"


def test_items_accumulate_across_frames_and_never_undo():
    manager = Recorder().manager()
    payload = manager.update([face(1)], frame({"uniform_shirt": "present"}), now=0.0)
    assert payload["seen"] == ["uniform_shirt"]
    payload = manager.update([face(1)], frame({"uniform_shirt": "not_detected",
                                               "black_shoes": "present"}), now=1.0)
    assert "uniform_shirt" in payload["seen"], "a frame that lost the shirt must not unmark it"
    assert "black_shoes" in payload["seen"]
    assert payload["phase"] == "checking"


def test_the_session_only_closes_once_every_item_is_judged():
    recorder = Recorder()
    manager = recorder.manager()
    payload = None
    for index, name in enumerate(UNIFORM_CLASSES):
        payload = manager.update([face(1)], frame({name: "present"}), now=float(index))
        assert payload["final"] == (index == len(UNIFORM_CLASSES) - 1)
    assert payload["phase"] == "complete"
    assert recorder.saved[-1].overall_status == "complete"
    assert recorder.mailed == [1], "the record is mailed when the check finishes"


def test_a_student_who_walks_away_is_saved_with_what_was_seen():
    recorder = Recorder()
    manager = recorder.manager(Limits(seconds=30, hold_seconds=4, reset_seconds=3))
    manager.update([face(1)], frame({"uniform_shirt": "present"}), now=0.0)
    payload = manager.update([], None, now=5.0)  # the hold has expired
    assert payload["phase"] == "incomplete"
    assert payload["final"] is True
    assert recorder.saved[-1].overall_status == "partial"
    assert recorder.saved[-1].statuses["uniform_shirt"] == "present"
    assert recorder.mailed == [1]


def test_a_wrong_colour_item_is_reported_as_non_uniform_not_present():
    recorder = Recorder()
    manager = recorder.manager()
    first = manager.update([face(1)], wrong_pants_frame(), now=0.0)
    assert first["phase"] == "checking", "one colour reading is not yet a violation"
    second = manager.update([face(1)], wrong_pants_frame(), now=1.0)
    assert second["phase"] == "non_uniform"
    assert second["wrong_colour"] == ["uniform_pants"]
    assert "uniform_pants" not in second["seen"]
    assert recorder.saved[-1].overall_status == "colour_violation"


def test_the_finished_card_stays_up_before_the_next_student():
    recorder = Recorder()
    manager = recorder.manager(Limits(seconds=30, hold_seconds=4, reset_seconds=3))
    for index, name in enumerate(UNIFORM_CLASSES):
        manager.update([face(1)], frame({name: "present"}), now=float(index))
    held = manager.update([face(2, "Bilal Ahmed")], frame({"tie": "present"}), now=6.0)
    assert held["student"]["row_id"] == 1, "the closed session is still on screen"
    started = manager.update([face(2, "Bilal Ahmed")], frame({"tie": "present"}), now=9.0)
    assert started["student"]["row_id"] == 2


def test_an_unavailable_model_is_not_woven_into_a_session():
    manager = Recorder().manager()
    payload = manager.update([face(1)], {"statuses": {}, "coverage": "unknown", "items": []}, now=0.0)
    assert payload["phase"] == "checking"
    assert payload["pending"] == list(UNIFORM_CLASSES)


@pytest.mark.parametrize("coverage", ["upper_body", "three_quarter", "full_body"])
def test_the_widest_framing_seen_wins(coverage: str):
    manager = Recorder().manager()
    manager.update([face(1)], frame({"uniform_shirt": "present"}, coverage="upper_body"), now=0.0)
    payload = manager.update([face(1)], frame({"tie": "present"}, coverage=coverage), now=1.0)
    assert payload["coverage"] == ("upper_body" if coverage == "upper_body" else coverage)


# --- what the overlay draws and what the card asks for ------------------------

def test_a_confirmed_item_keeps_its_box_when_the_frame_loses_it():
    manager = Recorder().manager()
    first = manager.update([face(1)], frame({"uniform_shirt": "present"}), now=0.0)
    box = first["boxes"]["uniform_shirt"]["box"]
    second = manager.update([face(1)], frame({"uniform_shirt": "not_detected",
                                              "black_shoes": "present"}), now=2.0)
    assert second["boxes"]["uniform_shirt"]["box"] == box
    assert second["boxes"]["uniform_shirt"]["status"] == "present"
    assert second["boxes"]["uniform_shirt"]["age"] == 2.0
    assert set(second["boxes"]) == {"uniform_shirt", "black_shoes"}


def test_a_lock_follows_the_camera_to_where_it_last_saw_the_item():
    reading = {"class": "uniform_shirt", "label": "Uniform shirt",
               "normalized": [0.3, 0.2, 0.7, 0.6]}
    manager = Recorder().manager()
    first = manager.update([face(1)], {"statuses": {"uniform_shirt": "present"},
                                        "coverage": "full_body", "confidence": {},
                                        "not_worn": [], "items": [reading]}, now=0.0)
    assert first["boxes"]["uniform_shirt"]["box"] == [0.3, 0.2, 0.7, 0.6]
    reading["normalized"] = [0.1, 0.1, 0.5, 0.5]
    second = manager.update([face(1)], {"statuses": {"uniform_shirt": "present"},
                                         "coverage": "full_body", "confidence": {},
                                         "not_worn": [], "items": [reading]}, now=1.0)
    assert second["boxes"]["uniform_shirt"]["box"] == [0.1, 0.1, 0.5, 0.5]


def test_a_garment_that_is_only_in_the_room_keeps_no_box():
    manager = Recorder().manager()
    payload = manager.update([face(1)], {"statuses": {"tie": "present"}, "coverage": "full_body",
                                         "confidence": {}, "not_worn": ["Tie"],
                                         "items": [{"class": "tie", "label": "Tie", "worn": False,
                                                    "normalized": [0.4, 0.1, 0.6, 0.3]}]}, now=0.0)
    assert "tie" not in payload["boxes"]


def test_a_colour_violation_is_locked_to_where_the_camera_saw_it():
    manager = Recorder().manager()
    manager.update([face(1)], wrong_pants_frame(), now=0.0)
    payload = manager.update([face(1)], wrong_pants_frame(), now=1.0)
    assert payload["phase"] == "non_uniform"
    entry = payload["boxes"]["uniform_pants"]
    assert entry["status"] == "wrong_colour" and entry["box"] == [0.2, 0.5, 0.45, 0.9]
    assert entry["note"] == "Uniform trousers is white, expected black"


def test_a_first_wrong_colour_reading_still_shows_its_box():
    manager = Recorder().manager()
    payload = manager.update([face(1)], wrong_pants_frame(), now=0.0)
    assert payload["phase"] == "checking", "one reading is not a verdict yet"
    entry = payload["boxes"]["uniform_pants"]
    assert entry["status"] == "checking" and entry["box"] == [0.2, 0.5, 0.45, 0.9]


def test_the_hint_asks_for_what_the_camera_has_not_seen():
    manager = Recorder().manager()
    near = manager.update([face(1)], frame({"uniform_shirt": "present"}, coverage="upper_body"),
                          now=0.0)
    assert near["hint"].startswith("Step back") and "black shoes" in near["hint"]
    wide = manager.update([face(1)], frame({name: "present" for name in UNIFORM_CLASSES[:-1]}),
                          now=1.0)
    assert wide["hint"] == "Now show your department / year badge"


def test_a_finished_session_keeps_every_box_and_asks_for_nothing():
    manager = Recorder().manager()
    payload = None
    for index, name in enumerate(UNIFORM_CLASSES):
        payload = manager.update([face(1)], frame({name: "present"}), now=float(index))
    assert payload["phase"] == "complete" and payload["hint"] == ""
    assert len(payload["boxes"]) == len(UNIFORM_CLASSES)

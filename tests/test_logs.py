"""One log out of two tables.

Camera attempts are written to recognition_events and everything an administrator
did is written to audit_logs, so the Logs page has to filter, search and page a
single stream built over both - without showing the same mark twice.
"""

from __future__ import annotations

import csv
import io

import pytest

from app.main import AUDIT_CATEGORIES, CATEGORY_OF_ACTION, DATABASE
from conftest import jpeg


@pytest.fixture
def busy_log(admin, enrolled_student, pipeline):
    """A log with a mark, a miss, an enrolment and a settings change in it."""
    admin.post("/api/recognition/recognize?uniform=false",
               files={"image": ("frame.jpg", jpeg(), "image/jpeg")})
    admin.post("/api/recognition/recognize?uniform=false",
               files={"image": ("frame.jpg", jpeg(), "image/jpeg")})
    admin.put("/api/settings", json={"recognition_threshold": 0.55, "session_minutes": 60})
    return admin


def rows(client, **filters):
    response = client.get("/api/audit", params=filters)
    assert response.status_code == 200
    return response.json()


def test_camera_attempts_and_console_actions_arrive_in_one_stream(busy_log):
    page = rows(busy_log)
    sources = {row["source"] for row in page["rows"]}
    assert sources == {"camera", "admin"}
    assert [row["confidence"] for row in page["rows"] if row["source"] == "camera"] == [1.0, 1.0]


def test_a_mark_written_to_both_tables_is_listed_once(busy_log):
    page = rows(busy_log, category="attendance")
    marks = [row for row in page["rows"] if row["action"] == "present"]
    assert len(marks) == 1
    assert marks[0]["source"] == "camera"
    assert "recognition" not in {row["action"] for row in rows(busy_log, actor="attendance-kiosk")["rows"]}


def test_each_category_holds_its_own_rows(busy_log):
    assert {row["action"] for row in rows(busy_log, category="settings")["rows"]} == {"settings_changed"}
    assert {row["action"] for row in rows(busy_log, category="students")["rows"]} == {"student_created"}
    assert {row["action"] for row in rows(busy_log, category="sign-in")["rows"]} == {"login"}
    assert {row["source"] for row in rows(busy_log, category="attendance")["rows"]} == {"camera"}
    assert rows(busy_log, category="email")["rows"] == []


def test_a_row_with_an_action_nobody_defined_is_still_reachable(busy_log):
    DATABASE.execute("INSERT INTO audit_logs(actor, action, detail) VALUES ('admin', 'time_travelled', 'proof')")

    page = rows(busy_log, category="system", q="proof")

    assert [row["action"] for row in page["rows"]] == ["time_travelled"]
    assert CATEGORY_OF_ACTION.get("time_travelled") is None


def test_the_search_looks_in_the_detail_and_the_names(busy_log):
    assert rows(busy_log, q="CSE-001")["total"] >= 1
    assert rows(busy_log, q="threshold")["total"] >= 1
    assert rows(busy_log, q="nothing_written_like_this")["total"] == 0


def test_a_percent_sign_in_the_box_searches_for_a_percent(busy_log):
    DATABASE.execute("INSERT INTO audit_logs(actor, action, detail) VALUES ('admin', 'note', '100% present')")

    assert rows(busy_log, q="100%")["total"] == 1
    assert rows(busy_log, q="100x")["total"] == 0


def test_the_page_is_a_window_but_the_count_is_the_whole_filter(busy_log):
    whole = rows(busy_log, limit=500)
    first = rows(busy_log, limit=2, offset=0)
    second = rows(busy_log, limit=2, offset=2)

    assert first["total"] == second["total"] == whole["total"]
    assert len(first["rows"]) == 2 and len(whole["rows"]) == whole["total"]
    assert {row["id"] for row in first["rows"]}.isdisjoint({row["id"] for row in second["rows"]})
    assert [row["at"] for row in whole["rows"]] == sorted((row["at"] for row in whole["rows"]), reverse=True)


def test_a_date_means_the_operators_own_day_not_the_servers(busy_log):
    DATABASE.execute("INSERT INTO audit_logs(actor, action, detail, event_time) "
                     "VALUES ('admin', 'login', 'early', '2026-10-17 02:00:00')")
    filters = {"action": "login", "q": "early", "since": "2026-10-17", "until": "2026-10-17"}

    assert rows(busy_log, tz_offset=-330, **filters)["total"] == 1  # 07:30 in Kolkata
    assert rows(busy_log, tz_offset=-780, **filters)["total"] == 1  # 15:00 in Wellington
    assert rows(busy_log, tz_offset=480, **filters)["total"] == 0   # 18:00 of the day before


def test_the_filter_bar_offers_only_what_actually_happened(busy_log):
    facets = rows(busy_log)["facets"]

    assert {item["category"] for item in facets["categories"] if item["count"]} == {
        "attendance", "students", "sign-in", "settings"}
    assert {item["actor"] for item in facets["actors"]} == {"admin", "CSE-001"}
    assert "present" in {item["action"] for item in facets["actions"]}
    assert facets["first_at"] <= facets["last_at"] and facets["total"] >= 5


def test_no_action_is_listed_under_two_categories():
    listed = [action for group in AUDIT_CATEGORIES.values() for action in group]
    assert len(listed) == len(set(listed))


def test_every_action_in_the_log_lands_in_one_of_the_headings(busy_log):
    for item in rows(busy_log)["facets"]["actions"]:
        assert item["category"] in {*AUDIT_CATEGORIES, "system"}


def test_the_export_carries_the_filter_too(busy_log):
    body = busy_log.get("/api/export/audit.csv", params={"category": "settings"}).text
    table = list(csv.reader(io.StringIO(body.lstrip("\ufeff"))))

    header = table.index(["Date", "Time", "Where", "Category", "What happened", "Who",
                          "Detail", "Score (%)"])
    assert any("Filtered by category settings" in row[0] for row in table[:header])
    rows_out = [row for row in table[header + 1:] if row]
    assert rows_out and all(row[3] == "settings" for row in rows_out)
    assert {"Settings changed", "Uniform settings changed", "Email settings changed",
            "Email connection changed"} >= {row[4] for row in rows_out}


def test_the_log_needs_a_session(client):
    assert client.get("/api/audit").status_code == 401
    assert client.get("/api/export/audit.csv").status_code == 401

"""The small readings a CSV report turns over: zones, percentages and detail lines.

These are the parts a reader cannot check by eye - a report that quietly shifted every
time by five and a half hours would still look tidy.
"""

from __future__ import annotations

from app.reports import colour_readings, date_time, percent, readable_detail, words


def test_a_naive_utc_stamp_becomes_the_operators_clock():
    # SQLite keeps "YYYY-MM-DD HH:MM:SS" as UTC; the console is at UTC+5:30.
    assert date_time("2026-10-17 14:08:24", -330) == ("2026-10-17", "19:38:24")


def test_an_iso_stamp_with_its_own_offset_is_still_read():
    assert date_time("2026-10-17T14:08:24+00:00", -330) == ("2026-10-17", "19:38:24")
    # The same instant written from a +05:30 clock, exported for a UTC reader.
    assert date_time("2026-10-17T19:38:24+05:30", 0) == ("2026-10-17", "14:08:24")


def test_a_day_crosses_to_the_next_date_when_the_zone_pushes_it():
    assert date_time("2026-10-17 20:00:00", -330) == ("2026-10-18", "01:30:00")


def test_text_that_is_not_a_stamp_is_passed_through():
    assert date_time("", -330) == ("", "")
    assert date_time("not a time", -330) == ("not a time", "")


def test_a_fraction_becomes_a_sortable_percentage():
    assert percent(0.5381) == "53.8"
    assert percent(None) == ""
    assert percent("unavailable") == ""


def test_underscores_become_words_and_the_first_letter_is_capitalised():
    assert words("login_failed") == "Login failed"
    assert words("") == ""


def test_a_detail_line_of_fields_reads_as_a_sentence():
    assert readable_detail("date=2026-10-18;removed=3") == "date: 2026-10-18, removed: 3"
    assert readable_detail("enabled=True evidence=True frequency=daily") == \
        "enabled: True, evidence: True, frequency: daily"


def test_a_sentence_that_happens_to_hold_an_equals_is_left_as_it_is():
    assert readable_detail("Face not recognised. Attendance was not recorded.") == \
        "Face not recognised. Attendance was not recorded."
    assert readable_detail("note about size=big") == "note about size=big"
    assert readable_detail("244R014") == "244R014"


def test_colours_are_named_with_the_shade_the_camera_saw():
    row = {"colour_json": '{"uniform_shirt": {"colour": "black", "expected": "blue",'
                          ' "ok": false}, "tie": {"colour": "red", "expected": "red", "ok": true}}'}
    assert colour_readings(row) == "Uniform shirt: black, should be blue; Tie: red"
    assert colour_readings({"colour_json": "broken"}) == ""

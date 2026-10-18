r"""The reports the console exports.

An office opens these in Excel, so a report is written for the person reading it rather
than for the database that stored it: a title and a generated-on line at the top, column
names in words, dates and times in the operator's own time zone, and verdicts in the same
phrases the screen and the e-mail already use. The identifiers that make a line traceable -
student id, model version, evidence photo reference - stay in.

Each report comes out as a styled workbook by default, because a CSV carries none of that
layout once Excel opens it; ``fmt="csv"`` still writes the plain text file for a script.

The log report is given its rows because the query lives with the filter bar in
``app/main.py``; the other two run their own SQL. All three are handed the live database
object, because the operator can switch it while the kiosk is running.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Sequence

from fastapi.responses import StreamingResponse

from . import config, spreadsheet
from .database import Database
from .mailer import COVERAGE_PHRASES, ITEM_LABELS, VERDICT_LABELS, parse_colours, parse_statuses
from .uniform import CLASS_LABELS, UNIFORM_CLASSES

# Excel only reads a CSV as UTF-8 when the file announces itself as such.
BOM = "﻿"
NAIVE_UTC = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}(:\d{2})?$")
FIELD = re.compile(r"(?:^|[;\s])([a-z][a-z0-9_]*)=")


def _zone(tz_offset: int) -> timezone:
    """The browser reports minutes *behind* UTC, so UTC+5:30 arrives as -330."""
    return timezone(timedelta(minutes=-max(-840, min(840, int(tz_offset or 0)))))


def moment(value: Any) -> datetime | None:
    """Read either stamp the system keeps: SQLite's naive UTC text, or ISO with an offset."""
    text = str(value or "").strip()
    if not text:
        return None
    if NAIVE_UTC.match(text):
        text = text.replace(" ", "T") + "Z"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def date_time(value: Any, tz_offset: int = 0) -> tuple[str, str]:
    """One stored instant as the two columns a reader wants: date, and time of day."""
    parsed = moment(value)
    if parsed is None:
        return str(value or ""), ""
    local = parsed.astimezone(_zone(tz_offset))
    return local.strftime("%Y-%m-%d"), local.strftime("%H:%M:%S")


def words(value: Any) -> str:
    """``login_failed`` as ``Login failed``."""
    text = str(value or "").replace("_", " ").strip()
    return sentence(text)


def sentence(value: Any) -> str:
    """A phrase written for the middle of a sentence, opened as a line of its own."""
    text = str(value or "").strip()
    return (text[:1].upper() + text[1:]) if text else ""


def percent(value: Any) -> str:
    """0.564 as ``56.4``: a number Excel can sort, with the scale named in the header."""
    try:
        return f"{float(value) * 100:.1f}"
    except (TypeError, ValueError):
        return ""


def readable_detail(value: Any) -> str:
    """``date=2026-10-18;removed=3`` as ``date: 2026-10-18, removed: 3``.

    Only a line built entirely of key=value fields is rewritten - a sentence that
    happens to hold an "=" is left alone. Writers split their fields on either a
    semicolon or a space, so both are read.
    """
    text = str(value or "").strip()
    marks = list(FIELD.finditer(text)) if "=" in text else []
    if not marks or marks[0].start():
        return text
    fields = []
    for index, mark in enumerate(marks):
        end = marks[index + 1].start() if index + 1 < len(marks) else len(text)
        fields.append((mark.group(1).replace("_", " "), text[mark.end():end].strip(" ;")))
    return ", ".join(f"{key}: {value}" for key, value in fields)


def item_label(status: Any) -> str:
    return ITEM_LABELS.get(str(status or ""), (words(status),))[0]


def verdict_label(status: Any) -> str:
    return VERDICT_LABELS.get(str(status or ""), (words(status),))[0]


def colour_readings(row: Any) -> str:
    """What the camera read off each garment, with the expectation only where it differs."""
    parts: list[str] = []
    for name, reading in parse_colours(row).items():
        if not isinstance(reading, dict) or not reading.get("colour"):
            continue
        label = CLASS_LABELS.get(name, words(name))
        seen = str(reading["colour"])
        parts.append(f"{label}: {seen}" if reading.get("ok")
                     else f"{label}: {seen}, should be {reading.get('expected', 'the uniform shade')}")
    return "; ".join(parts)


def csv_report(db: Database, name: str, title: str, columns: Sequence[str],
               rows: Iterable[Sequence[Any]],
               notes: Sequence[str] = (), tz_offset: int = 0) -> StreamingResponse:
    """One file, laid out the same way every time, so the next export is not a surprise.

    ``db`` is passed in rather than imported: the operator can switch the live database
    while the kiosk runs, and a report must name the one it was read from.
    """
    data = [list(row) for row in rows]
    body = io.StringIO()
    writer = csv.writer(body, lineterminator="\r\n")
    local = datetime.now(_zone(tz_offset))
    writer.writerow([f"{config.PRODUCT_SHORT} {config.RELEASE_VERSION} - {title}"])
    writer.writerow([f"Generated {local:%Y-%m-%d %H:%M:%S} local time"
                     f" from the {db.path.name} database"])
    writer.writerow([f"Records: {len(data)}"])
    for note in notes:
        writer.writerow([note])
    writer.writerow([])
    writer.writerow(columns)
    writer.writerows(data)
    return StreamingResponse(
        iter([BOM + body.getvalue()]), media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition":
                 f'attachment; filename="{config.PRODUCT_SHORT.lower()}-{name}-{local:%Y-%m-%d}.csv"'})


def sheet_report(db: Database, name: str, title: str, columns: Sequence[str],
                 rows: Iterable[Sequence[Any]], notes: Sequence[str] = (), tz_offset: int = 0,
                 numeric: Sequence[str] = ()) -> StreamingResponse:
    """The same table as a workbook, so it opens with the heading, widths and filters intact.

    A CSV cannot carry any of that: Excel shows it as unformatted text in one narrow column
    per field, re-dates ``2026-10-18`` into ``10/18/2026``, and hides the header row.
    """
    data = [list(row) for row in rows]
    local = datetime.now(_zone(tz_offset))
    payload = spreadsheet.build(
        f"{config.PRODUCT_SHORT} {config.RELEASE_VERSION} - {title}",
        (f"Generated {local:%Y-%m-%d %H:%M:%S} local time from the {db.path.name} database",
         f"Records: {len(data)}", *notes),
        columns, data, sheet_title=title, numeric=numeric)
    return StreamingResponse(
        iter([payload]), media_type=spreadsheet.XLSX_MEDIA_TYPE,
        headers={"Content-Disposition":
                 f'attachment; filename="{config.PRODUCT_SHORT.lower()}-{name}-{local:%Y-%m-%d}.xlsx"'})


def report(fmt: str, db: Database, name: str, title: str, columns: Sequence[str],
           rows: Iterable[Sequence[Any]], notes: Sequence[str] = (), tz_offset: int = 0,
           numeric: Sequence[str] = ()) -> StreamingResponse:
    """``xlsx`` for an office, ``csv`` for a script - the same rows either way."""
    if fmt == "csv":
        return csv_report(db, name, title, columns, rows, notes, tz_offset)
    return sheet_report(db, name, title, columns, rows, notes, tz_offset, numeric)


ATTENDANCE_COLUMNS = ("Date", "Time", "Student ID", "Full name", "Department", "E-mail on file",
                      "Register status", "Uniform verdict", "Match confidence (%)")


def attendance_report(db: Database, tz_offset: int = 0, fmt: str = "xlsx") -> StreamingResponse:
    rows = db.all(
        "SELECT a.attendance_date, a.first_seen_at, s.student_id, s.full_name, s.department, "
        "s.email, s.active, a.confidence, "
        "(SELECT u.overall_status FROM uniform_records u WHERE u.student_id = a.student_id "
        " AND date(u.event_time) = a.attendance_date "
        " ORDER BY u.event_time DESC LIMIT 1) AS uniform "
        "FROM attendance a JOIN students s ON s.id = a.student_id "
        "ORDER BY a.attendance_date DESC, a.first_seen_at DESC")
    body = []
    for row in rows:
        day, clock = date_time(row["first_seen_at"] or row["attendance_date"], tz_offset)
        body.append([day, clock, row["student_id"], row["full_name"], row["department"] or "",
                     row["email"] or "no address on file",
                     "Active" if row["active"] else "Archived",
                     verdict_label(row["uniform"]) if row["uniform"] else "Not checked",
                     percent(row["confidence"])])
    return report(fmt, db, "attendance", "Attendance register", ATTENDANCE_COLUMNS, body,
                  ("One row per student per day. Attendance is marked the first time the "
                   "kiosk recognises a face, before the uniform check finishes.",),
                  tz_offset, numeric=("Match confidence (%)",))


UNIFORM_COLUMNS = ("Date", "Time", "Student ID", "Full name", "Department",
                   *(CLASS_LABELS[name] for name in UNIFORM_CLASSES),
                   "Verdict", "Why", "What the camera saw", "Colours read", "Model", "Evidence file")


def uniform_report(db: Database, tz_offset: int = 0, fmt: str = "xlsx") -> StreamingResponse:
    # The register number is aliased: uniform_records.student_id is the internal row id,
    # and a plain u.* join would hide the readable one.
    rows = db.all(
        "SELECT u.*, s.student_id AS register_no, s.full_name, s.department "
        "FROM uniform_records u JOIN students s ON s.id = u.student_id ORDER BY u.event_time DESC")
    body = []
    for row in rows:
        statuses = parse_statuses(row)
        day, clock = date_time(row["event_time"], tz_offset)
        body.append([day, clock, row["register_no"], row["full_name"], row["department"] or "",
                     *(item_label(statuses[name]) for name in UNIFORM_CLASSES),
                     verdict_label(row["overall_status"]), sentence(row["failure_reason"]),
                     sentence(COVERAGE_PHRASES.get(row["coverage"] or "unknown",
                                                   words(row["coverage"]))),
                     colour_readings(row), row["model_version"],
                     row["evidence_image_path"] or "not stored"])
    return report(fmt, db, "uniform", "Uniform compliance", UNIFORM_COLUMNS, body,
                  ("Worn means seen on the student in the right colour. Wrong colour means the "
                   "garment is there but is not the uniform shade. Not seen means the camera "
                   "never confirmed it during that student's session.",), tz_offset)


LOG_COLUMNS = ("Date", "Time", "Where", "Category", "What happened", "Who", "Detail", "Score (%)")


def log_report(db: Database, rows: Sequence[Any], notes: Sequence[str] = (),
               tz_offset: int = 0, fmt: str = "xlsx") -> StreamingResponse:
    body = []
    for row in rows:
        day, clock = date_time(row["at"], tz_offset)
        body.append([day, clock,
                     "Kiosk camera" if row["source"] == "camera" else "Management console",
                     row["category"], words(row["action"]), row["actor"] or "",
                     readable_detail(row["detail"]), percent(row["confidence"])])
    return report(fmt, db, "logs", "Activity log", LOG_COLUMNS, body, notes, tz_offset,
                  numeric=("Score (%)",))

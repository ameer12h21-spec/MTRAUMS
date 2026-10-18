"""Uniform evidence photos, kept inside the database.

A photo used to be a loose `.jpg` in `data/evidence/`, which meant a backup of the
records did not contain the pictures that justify them, a database forwarded to another
laptop arrived without its gallery, and anyone with that folder open could look at a
student's face without this program agreeing to it. The bytes now live in the same file
as the row that points at them, under the same key that already protects face templates,
so one `.db` really is the whole record.

The stored reference stays `evidence/<name>.jpg` - the same string the uniform row, the
report and the dashboard link have always held - so only the reader changed.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # only for the annotations; the caller passes its own Database
    from .database import Database

log = logging.getLogger("aum.evidence")

PREFIX = "evidence/"
# The name a photo is filed under: a UTC-ish stamp and the student's row id.
NAME = re.compile(r"^[A-Za-z0-9._-]{1,96}\.jpg$")


def reference(name: str) -> str:
    """What a record stores for one photo."""
    return f"{PREFIX}{name}"


def name_of(value: str | None) -> str:
    """The file name inside a stored reference, or "" when it is not one of ours."""
    text = (value or "").strip()
    if text.startswith(PREFIX):
        text = text[len(PREFIX):]
    return text if NAME.match(text) else ""


def store(database: "Database", name: str, student_id: int, payload: bytes) -> str:
    """Write one photo, replacing whatever stood under that name."""
    database.execute(
        "INSERT OR REPLACE INTO evidence_images(name, student_id, image, bytes) VALUES (?,?,?,?)",
        (name, student_id, database.encrypt_bytes(payload), len(payload)))
    return reference(name)


def read(database: "Database", value: str | None) -> bytes | None:
    """The photo's bytes, or nothing if this database has no such picture.

    A file written on another laptop decrypts to nothing here, exactly like its face
    templates do, so the honest answer is that there is no photo to show.
    """
    name = name_of(value)
    if not name:
        return None
    row = database.one("SELECT image FROM evidence_images WHERE name=?", (name,))
    return database.decrypt_bytes(row["image"]) if row else None


def stored(database: "Database", value: str | None) -> bool:
    """Whether this database holds that photo - without opening it.

    A record can name a picture that is not there: it was taken on another laptop, or
    the photos were deleted from the console. E-mail asks first so a message never
    promises an attachment it cannot deliver.
    """
    name = name_of(value)
    return bool(name) and database.one(
        "SELECT 1 FROM evidence_images WHERE name=?", (name,)) is not None


def clear(database: "Database") -> int:
    """Drop every stored photo; returns how many went."""
    return database.modify("DELETE FROM evidence_images")


def migrate(database: "Database", directory: Path) -> int:
    """Move the photos of an older install into this database, then let the folder empty.

    Only files this database points at are taken, and a file is removed once its row is
    confirmed to read back byte for byte. Anything else is left where it is: it belongs
    to a database that has not been opened since, or it is an extra frame from a visit
    whose record already keeps one photo.
    """
    if not directory.is_dir():
        return 0
    moved = 0
    for value in [row["evidence_image_path"] for row in database.all(
            "SELECT DISTINCT evidence_image_path FROM uniform_records "
            "WHERE evidence_image_path IS NOT NULL")]:
        name = name_of(value)
        if not name:
            continue
        path = directory / name
        if not path.is_file():
            continue
        try:
            payload = path.read_bytes()
        except OSError:
            continue
        store(database, name, _owner(database, name), payload)
        if read(database, name) == payload:
            path.unlink(missing_ok=True)
            moved += 1
    if moved:
        left = sum(1 for item in directory.glob("*.jpg") if item.is_file())
        log.info("Moved %d evidence photo(s) into %s; %d file(s) still in %s",
                 moved, database.path.name, left, directory)
    return moved


def _owner(database: "Database", name: str) -> int | None:
    """The student a migrated photo belongs to, from the name the old writer used.

    A row with no owner is kept all the same - it is still evidence - it just does not
    disappear when a student is deleted, because nothing links it to one any more.
    """
    tail = name.rsplit("_", 1)[-1].split(".", 1)[0]
    try:
        row_id = int(tail)
    except ValueError:
        return None
    return row_id if database.one("SELECT id FROM students WHERE id=?", (row_id,)) else None

r"""End-to-end check of the whole kiosk flow using real model weights.

Runs the application in-process against a throw-away database, enrols a student
from the sample photos, then proves recognition, attendance, uniform checking and
the annotated evidence all work together.

    .venv\Scripts\python.exe scripts\smoke_test.py
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAMPLES = ROOT / "samples"


def images() -> list[Path]:
    faces = sorted(SAMPLES.glob("face_*.jpg"))
    if len(faces) < 2:
        raise SystemExit("samples/face_*.jpg are missing. They are photographs of real students, so "
                         "they are not committed - copy the samples folder from a working installation, "
                         "or put two photos of one volunteer's face there.")
    return faces


def report_uniform(pipeline, label: str, path: Path) -> None:
    """Run the real engines over one photo and print what counts as worn."""
    from app.pipeline import anchor_face_box
    from app.uniform import COLOUR_RULES

    content = path.read_bytes()
    _, faces, _, _ = pipeline.engine.detect_in_bytes(content, embed=False)
    anchor = anchor_face_box(faces)
    result = pipeline.uniform.detect(content, face_box=anchor).as_payload()
    verdicts = [f"{item['label']} -> {(item.get('colour') or {}).get('colour', 'not measured')}"
                f"{' (ok)' if item.get('colour_ok') else ' (WRONG)'}"
                for item in result["items"] if item["class"] in COLOUR_RULES]
    print(f"            {label}: {path.name} overall={result['overall_status']} "
          f"coverage={result['coverage']} faces={len(faces)} anchored={'yes' if anchor else 'no'}")
    for verdict in verdicts or ["nothing classified"]:
        print(f"              {verdict}")
    if result["not_worn"]:
        print(f"              seen but not worn: {', '.join(result['not_worn'])}")
    if result["colour_issues"]:
        print(f"              violations: {'; '.join(result['colour_issues'])}")


def far_field_frame(path: Path, scratch: Path, face_px: int = 90) -> Path:
    """The same student with their face only `face_px` tall, as a 640x360 camera sees
    somebody standing two metres back. Written next to the scratch folder, not samples."""
    import cv2
    import numpy as np

    photo = cv2.imread(str(path))
    if photo is None:
        raise SystemExit(f"{path} could not be read")
    height, width = photo.shape[:2]
    scale = face_px / height
    small = cv2.resize(photo, (max(1, int(width * scale)), max(1, int(height * scale))))
    canvas = np.full((360, 640, 3), 46, dtype=np.uint8)
    x = min(640 - small.shape[1] - 2, 400)
    y = min(360 - small.shape[0] - 2, 20)
    canvas[max(0, y):max(0, y) + small.shape[0], max(0, x):max(0, x) + small.shape[1]] = small
    target = scratch / f"far_{face_px}.jpg"
    cv2.imwrite(str(target), canvas, [cv2.IMWRITE_JPEG_QUALITY, 62])
    return target


def report_far_field(client, path: Path, scratch: Path) -> None:
    """A small face used to read as an empty room; now it should still name the student."""
    for size, expect in ((130, "matched"), (90, "matched"), (60, "seen")):
        frame = far_field_frame(path, scratch, size)
        payload = upload(client, "/api/recognition/recognize?uniform=false", frame).json()
        found = payload["faces"]
        origin = found[0]["origin"] if found else "-"
        similarity = (found[0].get("match") or {}).get("similarity") if found else None
        seen = bool(found)
        ok = payload["status"] == expect if expect == "matched" else seen
        # A 60 px face is found and reported, but deliberately not marked: enlarged
        # pixels are held to a stricter score, so this line says "seen", not "present".
        check(f"face {size} px tall {'is still recognised' if expect == 'matched' else 'is still seen'}", ok,
              f"status={payload['status']} origin={origin} similarity={similarity} "
              f"{payload['message']} timings={payload['timings']}")
        print(f"            {size} px -> {payload['status']} via {origin}, "
              f"similarity {similarity}, {payload['timings']['total_ms']} ms")


def report_logs(client) -> None:
    """The Logs page must answer "what happened to this student" without paging by hand."""
    page = client.get("/api/audit", params={"category": "attendance", "limit": 5}).json()
    marks = [row for row in page["rows"] if row["action"] in ("present", "repeat")]
    check("logs filter to one category", page["total"] >= len(marks) and len(page["rows"]) <= 5,
          f"total={page['total']} rows={len(page['rows'])}")
    check("the attendance mark is in the log", bool(marks), str(page["rows"][:2]))
    check("a search finds the student by id",
          client.get("/api/audit", params={"q": "SMOKE-001"}).json()["total"] >= 1)
    check("a search hides everything else",
          client.get("/api/audit", params={"q": "no-such-thing-anywhere"}).json()["total"] == 0)
    check("an actor filter works", client.get("/api/audit", params={"actor": "admin"}).json()["total"] >= 1)
    today = datetime.now(timezone.utc).date().isoformat()
    check("a date the operator picked means their own day",
          client.get("/api/audit", params={"since": today, "tz_offset": -330}).json()["total"] >= 1)
    check("a future date is an empty log",
          client.get("/api/audit", params={"since": "2030-01-01"}).json()["total"] == 0)
    facets = page["facets"]
    check("the filter bar knows what exists",
          any(item["category"] == "attendance" and item["count"] for item in facets["categories"])
          and any(item["actor"] == "admin" for item in facets["actors"]), str(facets["categories"][:3]))
    export = client.get("/api/export/audit.csv", params={"category": "attendance"}).text
    lines = [line for line in export.splitlines() if line.strip()]
    header = next((i for i, line in enumerate(lines) if line.startswith("Date,Time,Where")),
                   None)
    check("the filtered log exports",
          "Activity log" in lines[0] and header is not None and len(lines) > header + 1,
          " | ".join(lines[:4])[:120])
    print(f"            {page['total']} attendance row(s), {facets['total']} in the log, "
          f"{facets['first_at']} -> {facets['last_at']}")


def main() -> int:
    scratch = Path(tempfile.mkdtemp(prefix="frs-smoke-"))
    database_file = scratch / "smoke.db"
    os.environ["FACE_DB_PATH"] = str(database_file)
    # The Fernet key belongs to data\keys\ and would be created there, so a verified
    # release folder would quietly ship an encryption key generated on the build machine.
    os.environ["FRS_ENCRYPTION_KEY_FILE"] = str(scratch / "smoke.key")
    os.environ["FRS_ADMIN_PASSWORD"] = "Smoke-Test-2026"
    os.environ["FRS_SKIP_WARMUP"] = "1"

    from fastapi.testclient import TestClient

    from app import config, evidence
    from app.main import DATABASE, PIPELINE, app
    from app.uniform import COLOUR_RULES

    # Downloaded backups go to the scratch folder, never into the real data/backups.
    # Evidence photos live in the database now, so the evidence folder stays empty and
    # the check below counts stored rows instead of files.
    config.EVIDENCE_DIR = scratch / "evidence"
    config.BACKUPS_DIR = scratch / "backups"

    faces = images()
    client = TestClient(app)
    with client:  # runs lifespan: creates the admin
        print(f"python      {sys.version.split()[0]}")
        print(f"database    {database_file.name}")
        PIPELINE.warmup()
        print(f"engines     face={PIPELINE.engine.available} uniform={PIPELINE.uniform.available}")

        status = client.get("/api/status").json()
        check("face engine loaded", status["recognition_available"], status.get("face_error", ""))
        check("uniform engine loaded", status["uniform_available"], status.get("uniform_error", ""))

        login = client.post("/api/auth/login", json={"username": "admin", "password": "Smoke-Test-2026"})
        check("admin sign-in", login.status_code == 200, str(login.json()))

        student = client.post("/api/students", json={"student_id": "SMOKE-001", "full_name": "Smoke Tester",
                                                     "department": "Testing", "email": ""})
        check("student created", student.status_code == 200, str(student.json()))
        pk = student.json()["id"]

        for pose, path in zip(("center", "left", "right", "up", "down"), [faces[0]] * 5):
            response = upload(client, f"/api/students/{pk}/enroll", path, {"pose": pose})
            check(f"enrol {pose}", response.status_code == 200, str(response.json().get("detail", "")))
        body = upload(client, f"/api/students/{pk}/enroll", faces[0], {"pose": "center"})
        check("enrolment complete", body.json().get("complete") is True, body.json().get("message", ""))

        rows = client.get("/api/students").json()
        enrolled = [row for row in rows if row["id"] == pk][0]
        check("gallery sees five poses", enrolled["sample_count"] == 5 and not enrolled["needs_reenrollment"],
              json.dumps({key: enrolled[key] for key in ("sample_count", "embedding_version")}))

        recognition = upload(client, "/api/recognition/recognize?uniform=true", faces[0])
        payload = recognition.json()
        check("same photo matches", payload["status"] == "matched",
              f"status={payload['status']} {payload['message']}")
        best = payload["faces"][0]["match"]
        print(f"            similarity {best['similarity']} (runner-up {best['runner_up']})")
        check("attendance recorded", payload.get("attendance", {}).get("result") == "present",
              str(payload.get("attendance")))
        check("bounding box returned", len(payload["faces"][0]["normalized"]) == 4,
              str(payload["faces"][0]["normalized"]))
        print(f"            timings {payload['timings']}")

        report_far_field(client, faces[0], scratch)

        second = upload(client, "/api/recognition/recognize?uniform=false", faces[1])
        print(f"            different face -> {second.json()['status']} "
              f"similarity={second.json()['faces'][0].get('match')} timings={second.json()['timings']}")

        repeat = upload(client, "/api/recognition/recognize?uniform=false", faces[0])
        check("one mark per day", repeat.json().get("attendance", {}).get("result") == "repeat",
              str(repeat.json().get("attendance")))

        check("attendance listed", len(client.get("/api/attendance").json()) == 1)
        uniform_rows = client.get("/api/uniform-records").json()
        check("uniform record stored", len(uniform_rows) == 1, str(uniform_rows[:1]))

        preview = upload(client, "/api/vision/preview", faces[0])
        check("preview is detection only", preview.status_code == 200 and len(preview.json()["faces"]) >= 1,
              str(preview.json()))
        check("preview leaks no biometrics", "embedding" not in preview.text)

        settings = client.put("/api/uniform/settings", json={"evidence_enabled": True, "live_uniform_enabled": True})
        check("uniform settings saved", settings.status_code == 200)
        evidence_before = DATABASE.one("SELECT COUNT(*) AS n FROM evidence_images")["n"]
        upload(client, "/api/recognition/recognize?uniform=true", faces[0])
        photos = DATABASE.all("SELECT name, image FROM evidence_images")
        check("annotated evidence stored", len(photos) >= evidence_before + 1,
              f"{evidence_before} -> {len(photos)}")
        check("stored evidence decrypts to a photo",
              all(evidence.read(DATABASE, photo["name"])[:3] == b"\xff\xd8\xff" for photo in photos))
        check("stored evidence is not plain bytes in the file",
              all(b"\xff\xd8\xff" not in bytes(photo["image"])[:64] for photo in photos))
        check("no photo is left loose on disk", not list(config.EVIDENCE_DIR.glob("*.jpg")))

        checked = upload(client, "/api/uniform/check", faces[0])
        payload = checked.json()
        items = payload["items"]
        check("uniform boxes returned", all(len(item["normalized"]) == 4 for item in items),
              f"{len(items)} box(es)")
        graded = [item for item in items if item["class"] in COLOUR_RULES]
        check("graded boxes carry a colour verdict",
              all("colour_ok" in item and "expected_colour" in item for item in graded),
              str([item["class"] for item in items]))
        check("the check payload separates unworn clothing",
              isinstance(payload.get("unworn"), list) and isinstance(payload.get("not_worn"), list),
              str(sorted(payload)))
        print(f"            uniform overall={payload['overall_status']} coverage={payload['coverage']} "
              f"worn={len(items)} not worn={payload['not_worn']}")

        report_uniform(PIPELINE, "face photo", faces[0])
        validation = sorted((ROOT / "datasets" / "uniform" / "valid" / "images").glob("*.jpg"))
        if validation:
            report_uniform(PIPELINE, "training photo", validation[0])
        else:
            print("            datasets/uniform/valid/images is empty, colour rules checked by "
                  "scripts/check_uniform_rules.py")

        report_logs(client)

        diagnostics = client.get("/api/diagnostics").json()
        check("diagnostics runnable", "recommendations" in diagnostics, str(diagnostics.get("detail")))
        print(f"            recommendations: {diagnostics['recommendations'] or 'none'}")

        websockets_ok = websocket_boxes(client, faces[0])
        check("live websocket streams boxes", websockets_ok, "see /ws/live")

        locked, detail = kiosk_boxes_over_ws(client, faces[0])
        check("kiosk session keeps every box it confirmed", locked, detail)

        check("csv exports", client.get("/api/export/attendance.csv").text.count("\n") >= 2)
        backup = client.get("/api/data/backup")
        check("database backup", backup.status_code == 200 and len(backup.content) > 4096)

    try:
        shutil.rmtree(scratch, ignore_errors=True)
    except OSError:
        pass  # Windows keeps the database handle until the interpreter exits
    print("\nSmoke test finished.")
    return 0 if not FAILED else 1


FAILED: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  {detail}" if detail and not ok else ""))
    if not ok:
        FAILED.append(label)


def upload(client, url: str, path: Path, data: dict | None = None):
    with path.open("rb") as handle:
        payload = {"image": (path.name, io.BytesIO(handle.read()), "image/jpeg")}
        return client.post(url, files=payload, data=data or {})


def websocket_boxes(client, path: Path) -> bool:
    """The test client supports websocket_connect, so the live overlay is covered."""
    with path.open("rb") as handle:
        content = handle.read()
    with client.websocket_connect("/ws/live?mode=preview") as socket:
        socket.send_bytes(content)
        result = socket.receive_json()
    return bool(result.get("faces")) and len(result["faces"][0]["normalized"]) == 4


def kiosk_boxes_over_ws(client, path: Path) -> tuple[bool, str]:
    """The kiosk stream locks one student and keeps every box it has confirmed."""
    with path.open("rb") as handle:
        content = handle.read()
    session: dict = {}
    with client.websocket_connect("/ws/live?mode=kiosk") as socket:
        for _ in range(3):
            socket.send_bytes(content)
            session = socket.receive_json().get("session") or {}
            if session.get("boxes"):
                break
    boxes = session.get("boxes") or {}
    ok = bool(session.get("locked")) and all(len(box.get("box", [])) == 4 for box in boxes.values())
    return ok, f"{len(boxes)} locked box(es), pending={session.get('pending')}, hint={session.get('hint')!r}"


if __name__ == "__main__":
    raise SystemExit(main())

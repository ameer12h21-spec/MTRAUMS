"""The daily attendance e-mail: what is queued, how it reads, how it is delivered.

Delivery runs against a recorder that stands in for smtplib, so no test can reach a
mail server. The outbox rules that matter on a kiosk - one message per student per
day, backoff after a failure, no retry of a refused address - are checked against the
same rows the scan path writes.
"""

from __future__ import annotations

import json
import smtplib
import time

import pytest

from app import config, evidence, mailer
from app.mailer import (
    MailQueue,
    Notice,
    Rendered,
    build_message,
    render_html,
    render_text,
    subject_for,
    valid_address,
)
from app.main import DATABASE
from app.uniform import CLASS_LABELS, UNIFORM_CLASSES

from conftest import jpeg, reset_database

SMTP_PASSWORD = "super-secret-app-password"


def set_setting(key: str, value: str) -> None:
    DATABASE.execute("INSERT INTO settings(key, value) VALUES (?, ?) "
                     "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))


def row(message_id: int):
    return DATABASE.one("SELECT * FROM emails WHERE id=?", (message_id,))


def stored_photo(name: str = "scan.jpg", student_pk: int = 1) -> str:
    """Put one annotated frame in the database and return what a record points at."""
    from app import evidence

    seed_student(student_pk)
    evidence.store(DATABASE, name, student_pk, jpeg().read())
    return evidence.reference(name)


def seed_student(pk: int, email: str = "ada@college.edu") -> int:
    """The outbox points at a real student, so the rows tests write stay honest."""
    DATABASE.execute("INSERT OR IGNORE INTO students(id, student_id, full_name, department, email) "
                     "VALUES (?,?,?,?,?)", (pk, f"CSE-{pk:03d}", "Ada Lovelace",
                                            "Computer Science", email))
    return pk


def notice(**overrides) -> Notice:
    payload = dict(address="ada@college.edu", full_name="Ada Lovelace", student_id="CSE-001",
                   department="Computer Science", send_date="2026-10-16",
                   marked_at="2026-10-16T04:10:00+00:00", student_pk=1, confidence=0.83,
                   overall="complete", reason="", coverage="full_body",
                   statuses={name: "present" for name in UNIFORM_CLASSES},
                   colours={"uniform_shirt": {"colour": "blue", "expected": "blue", "ok": True}})
    payload.update(overrides)
    return Notice(**payload)


def raiser(error: Exception):
    """A stand-in method that fails the way a mail server would."""
    def inner(*_args, **_kwargs):
        raise error
    return inner


class FakeSMTP:
    """Records what was handed over, and can be told to refuse one address."""

    def __init__(self):
        self.sent = []
        self.failures: dict[str, Exception] = {}
        self.quit_calls = 0
        self.closed = 0

    def send_message(self, message):
        failure = self.failures.get(message["To"])
        if failure is not None:
            raise failure
        self.sent.append(message)

    def quit(self):
        self.quit_calls += 1

    def close(self):
        self.closed += 1


@pytest.fixture(autouse=True)
def no_transport(monkeypatch):
    """Whatever the developer has in .env or saved on the Settings page, this file
    must never dial a real server. Both the live values and the defaults they fall
    back to are cleared, because starting the app re-applies the defaults."""
    for name in config.EMAIL_EDITABLE:
        value = {"SMTP_PORT": 587, "SMTP_SECURITY": "starttls"}.get(name, "")
        monkeypatch.setattr(config, name, value)
        monkeypatch.setitem(config.ENV_EMAIL_DEFAULTS, name, value)


@pytest.fixture
def mail_queue(no_transport, monkeypatch):
    """A configured queue whose transport is the recorder."""
    reset_database()
    seed_student(1)
    seed_student(2, "bob@college.edu")
    client = FakeSMTP()
    monkeypatch.setattr(config, "SMTP_HOST", "smtp.test.example")
    monkeypatch.setattr(config, "SMTP_PORT", 587)
    monkeypatch.setattr(config, "SMTP_SECURITY", "starttls")
    monkeypatch.setattr(config, "SMTP_USERNAME", "kiosk@test.example")
    monkeypatch.setattr(config, "SMTP_PASSWORD", SMTP_PASSWORD)
    monkeypatch.setattr(config, "EMAIL_FROM", "kiosk@test.example")
    monkeypatch.setattr(mailer, "_open_smtp", lambda: client)
    set_setting("email_enabled", "1")
    set_setting("email_attach_evidence", "1")
    return MailQueue(DATABASE), client


# ------------------------------------------------------------------ addressing

def test_valid_address_accepts_a_single_plain_address():
    assert valid_address("ada@college.edu")
    assert valid_address("a.b+c@sub.domain.co")


@pytest.mark.parametrize("value", ["", " ada@college.edu", "ada@college.edu ",
                                   "ada@college.edu, bob@college.edu",
                                   "Ada <ada@college.edu>",
                                   "ada@college.edu\r\nBcc: attacker@example.com",
                                   "ada@college", "a" * 160 + "@college.edu", None, 42])
def test_valid_address_refuses_lists_display_names_and_control_characters(value):
    assert not valid_address(value)


# -------------------------------------------------------------------- rendering

def test_subject_names_the_day_and_the_verdict():
    assert subject_for(notice()) == "[MTRAUMS] Attendance 2026-10-16 - Uniform complete"
    assert "Wrong colour" in subject_for(notice(overall="colour_violation"))


def test_the_text_version_lists_every_uniform_item():
    body = render_text(notice())
    for label in CLASS_LABELS.values():
        assert label in body
    assert "Roll number  : CSE-001" in body
    assert "Ada Lovelace" in body


def test_a_hostile_name_cannot_write_html_into_the_message():
    body = render_html(notice(full_name='<script>alert("x")</script>',
                              reason='<img src=x onerror=alert(1)>'))
    assert "<script>alert" not in body
    assert "<img src=x" not in body
    assert "&lt;script&gt;" in body


def test_a_newline_in_a_header_value_cannot_add_a_second_header():
    message = build_message(DATABASE, Rendered(address="ada@college.edu",
                                               subject="Attendance\r\nBcc: attacker@example.com",
                                               text="body", body="<p>body</p>"))
    assert message["Bcc"] is None
    assert message["Subject"] == "Attendance Bcc: attacker@example.com"
    assert message["Auto-Submitted"] == "auto-generated"


def test_the_scan_is_attached_inline():
    reference = stored_photo()
    images = [part for part in build_message(DATABASE, Rendered.from_notice(
        notice(attachment=reference))).walk()
        if part.get_content_type() == "image/jpeg"]
    assert len(images) == 1
    assert images[0]["Content-ID"] == "<uniform-scan>"
    assert images[0]["Content-Disposition"].startswith("inline")
    assert 'src="cid:uniform-scan"' in render_html(notice(attachment=reference))


def test_a_message_that_names_a_photo_the_database_does_not_hold_goes_without_one():
    """Clearing evidence from the console must not make a queued message fail."""
    stored = stored_photo()
    assert evidence.clear(DATABASE) == 1
    images = [part for part in build_message(DATABASE, Rendered.from_notice(
        notice(attachment=stored))).walk() if part.get_content_type() == "image/jpeg"]
    assert images == []


def test_a_message_carries_both_a_text_and_an_html_copy():
    kinds = [part.get_content_type() for part in
             build_message(DATABASE, Rendered.from_notice(notice())).walk()
             if not part.is_multipart()]
    assert kinds == ["text/plain", "text/html"]


# ------------------------------------------------------------------------ queue

def test_submit_stores_the_rendered_message_once(mail_queue):
    queue, _ = mail_queue
    message_id = queue.submit(notice())["id"]
    again = queue.submit(notice(reason="changed after the first scan"))
    assert again["reason"] == "already_queued" and again["id"] == message_id
    assert row(message_id)["subject"].endswith("Uniform complete")
    assert "changed after the first scan" not in row(message_id)["body_text"]


def test_each_day_is_its_own_message(mail_queue):
    queue, _ = mail_queue
    assert queue.submit(notice(send_date="2026-10-15"))["queued"] is True
    assert queue.submit(notice(send_date="2026-10-16"))["queued"] is True
    assert queue.submit(notice(send_date="2026-10-15"))["reason"] == "already_queued"


def test_the_daily_choice_mails_a_student_once_a_day(mail_queue):
    queue, _ = mail_queue
    first = queue.submit(notice(visit_at="2026-10-17T08:15:00+00:00"))
    again = queue.submit(notice(visit_at="2026-10-17T13:40:00+00:00"))
    assert again["reason"] == "already_queued" and again["id"] == first["id"]
    assert row(first["id"])["purpose"] == "daily_attendance"


def test_the_every_visit_choice_mails_each_visit_separately(mail_queue):
    queue, client = mail_queue
    set_setting("email_frequency", "every_visit")
    morning = queue.submit(notice(visit_at="2026-10-17T08:15:00+00:00"))
    afternoon = queue.submit(notice(visit_at="2026-10-17T13:40:00+00:00",
                                    overall="partial"))
    assert morning["queued"] and afternoon["queued"]
    assert [row(i)["purpose"] for i in (morning["id"], afternoon["id"])] == \
        ["daily_attendance#081500", "daily_attendance#134000"]
    queue.flush()
    assert [message["To"] for message in client.sent] == ["ada@college.edu"] * 2


def test_a_forced_send_reuses_one_row_whatever_the_choice(mail_queue):
    queue, _ = mail_queue
    set_setting("email_frequency", "every_visit")
    first = queue.submit(notice(visit_at="2026-10-17T08:15:00+00:00"), force=True)
    again = queue.submit(notice(visit_at="2026-10-17T13:40:00+00:00"), force=True)
    assert first["id"] == again["id"]
    assert row(first["id"])["purpose"] == "daily_attendance"


def test_the_frequency_is_read_back_as_the_panel_set_it(mail_queue):
    queue, _ = mail_queue
    assert queue.status()["frequency"] == "daily"
    assert queue.every_visit() is False
    set_setting("email_frequency", "EVERY_VISIT ")
    assert queue.frequency() == "every_visit" and queue.every_visit() is True
    set_setting("email_frequency", "hourly")
    # A hand-edited settings table cannot put the queue into an unknown mode.
    assert queue.frequency() == "daily"


def test_an_unusable_address_is_never_queued(mail_queue):
    queue, _ = mail_queue
    report = queue.submit(notice(address="Ada <ada@college.edu>"))
    assert report["queued"] is False and report["reason"] == "no_valid_address"
    assert DATABASE.one("SELECT COUNT(*) AS n FROM emails")["n"] == 0


def test_the_master_switch_holds_mail_back_but_send_still_works(mail_queue):
    queue, _ = mail_queue
    set_setting("email_enabled", "0")
    assert queue.submit(notice())["reason"] == "disabled"
    assert queue.submit(notice(), force=True)["queued"] is True


def test_the_evidence_toggle_decides_whether_the_photo_travels(mail_queue):
    queue, _ = mail_queue
    reference = stored_photo()
    set_setting("email_attach_evidence", "0")
    hidden = queue.submit(notice(attachment=reference))
    assert hidden["queued"] is True and hidden["attachment"] is False
    assert row(hidden["id"])["attachment_path"] is None
    set_setting("email_attach_evidence", "1")
    shown = queue.submit(notice(attachment=reference, send_date="2026-10-14"))
    assert shown["attachment"] is True and row(shown["id"])["attachment_path"] == reference


def test_a_forced_send_rewrites_the_stored_message(mail_queue):
    queue, _ = mail_queue
    message_id = queue.submit(notice())["id"]
    assert queue.submit(notice(overall="colour_violation"), force=True)["id"] == message_id
    assert row(message_id)["status"] == "queued"
    assert "Wrong colour" in row(message_id)["subject"]


# -------------------------------------------------------------------- delivery

def test_flush_sends_everything_due_and_marks_it_sent(mail_queue):
    queue, client = mail_queue
    message_id = queue.submit(notice())["id"]
    assert queue.flush() == {"sent": 1, "failed": 0, "skipped": "", "reason": ""}
    stored = row(message_id)
    assert stored["status"] == "sent" and stored["attempts"] == 1 and stored["sent_at"]
    assert client.sent[0]["To"] == "ada@college.edu"
    assert client.quit_calls == 1
    assert queue.flush()["sent"] == 0  # a sent message is never sent twice


def test_an_unreachable_server_costs_no_attempts(mail_queue, monkeypatch):
    queue, _ = mail_queue
    message_id = queue.submit(notice())["id"]
    monkeypatch.setattr(mailer, "_open_smtp", raiser(OSError("connection refused")))
    report = queue.flush()
    assert report["skipped"] == "unreachable" and "connection refused" in report["reason"]
    stored = row(message_id)
    assert stored["status"] == "queued" and stored["attempts"] == 0


def test_a_temporary_failure_waits_before_the_next_try(mail_queue, monkeypatch):
    queue, client = mail_queue
    message_id = queue.submit(notice())["id"]
    monkeypatch.setattr(client, "send_message", raiser(OSError("421 try later")))
    assert queue.flush()["failed"] == 1
    stored = row(message_id)
    assert stored["status"] == "queued" and stored["attempts"] == 1
    assert "421 try later" in stored["last_error"]
    assert stored["next_attempt_at"] > mailer._stamp()
    assert queue.flush()["failed"] == 0  # still inside the backoff window
    waiting = queue.flush()
    assert waiting["skipped"] == "waiting" and "next attempt" in waiting["reason"]


def test_the_panel_button_drains_a_message_that_is_still_waiting(mail_queue):
    queue, client = mail_queue
    message_id = queue.submit(notice())["id"]
    client.failures["ada@college.edu"] = OSError("421 try later")
    queue.flush()
    assert row(message_id)["next_attempt_at"] > mailer._stamp()
    assert queue.flush()["skipped"] == "waiting"
    del client.failures["ada@college.edu"]
    assert queue.flush(force=True)["sent"] == 1  # *everything queued* means now


def test_a_refused_recipient_is_not_retried(mail_queue):
    queue, client = mail_queue
    message_id = queue.submit(notice())["id"]
    client.failures["ada@college.edu"] = smtplib.SMTPRecipientsRefused(
        {"ada@college.edu": (550, b"user unknown")})
    assert queue.flush()["failed"] == 1
    stored = row(message_id)
    assert stored["status"] == "failed" and "refused" in stored["last_error"]
    assert queue.flush()["failed"] == 0 and client.sent == []


def test_a_rejected_login_fails_the_queue_instead_of_locking_the_account(mail_queue, monkeypatch):
    queue, client = mail_queue
    first = queue.submit(notice())["id"]
    second = queue.submit(notice(address="bob@college.edu", student_pk=2))["id"]
    # Logging in happens while connecting, so this is how a bad password arrives.
    monkeypatch.setattr(mailer, "_open_smtp",
                        raiser(smtplib.SMTPAuthenticationError(535, b"bad login")))
    report = queue.flush()
    assert report["failed"] == 2 and "login rejected" in report["reason"]
    assert row(first)["status"] == "failed" and row(second)["status"] == "failed"
    assert "login rejected" in row(first)["last_error"]
    assert client.sent == []


class HungUpOnLogin:
    """A server that takes the call, secures it, then drops us at the password.

    This is exactly what Gmail does to an expired App Password: no 535, just a closed
    socket, which reads like an outage unless it is classified where it happens.
    """

    def __init__(self, *_args, **_kwargs):
        self.closed = 0

    def ehlo(self):
        return 250, b"ok"

    def has_extn(self, keyword):
        return keyword == "starttls"

    def starttls(self, context=None):
        return 200, b"ok"

    def login(self, *_args):
        raise smtplib.SMTPServerDisconnected("Connection unexpectedly closed")

    def close(self):
        self.closed += 1


def test_open_smtp_calls_a_login_hang_up_a_refused_password(no_transport, monkeypatch):
    monkeypatch.setattr(config, "SMTP_HOST", "smtp.test.example")
    monkeypatch.setattr(config, "SMTP_SECURITY", "starttls")
    monkeypatch.setattr(config, "SMTP_USERNAME", "kiosk@test.example")
    monkeypatch.setattr(config, "SMTP_PASSWORD", SMTP_PASSWORD)
    monkeypatch.setattr(config, "EMAIL_FROM", "kiosk@test.example")
    monkeypatch.setattr(smtplib, "SMTP", HungUpOnLogin)
    with pytest.raises(mailer.LoginRefused) as caught:
        mailer._open_smtp()
    text = str(caught.value)
    assert "closed it while signing in" in text and SMTP_PASSWORD not in text


def test_a_login_hang_up_retries_then_reports_the_password(mail_queue, monkeypatch):
    queue, _ = mail_queue
    message_id = queue.submit(notice())["id"]
    monkeypatch.setattr(mailer, "_open_smtp",
                        raiser(mailer.LoginRefused("The mail server closed the connection "
                                                   "while signing in.")))

    def due_now() -> None:
        """Skip the backoff wait, so one drain can be followed by the next."""
        DATABASE.execute("UPDATE emails SET next_attempt_at=? WHERE id=?",
                         ("2000-01-01T00:00:00+00:00", message_id))

    report = queue.flush()
    assert report["skipped"] == "login" and report["waiting"] == 1 and report["failed"] == 0
    assert "App Password" in report["hint"]
    stored = row(message_id)
    # A server having a bad minute is not the operator's fault, so the message waits
    # and tries again - but it now costs an attempt, which the old behaviour of
    # leaving every row at "queued, 0 tries" forever did not.
    assert stored["status"] == "queued" and stored["attempts"] == 1
    assert "login interrupted" in stored["last_error"]
    for _ in range(config.EMAIL_MAX_ATTEMPTS):
        due_now()
        queue.flush()
    stored = row(message_id)
    assert stored["status"] == "failed" and "login interrupted" in stored["last_error"]


def test_a_mistyped_gmail_password_is_named_in_the_advice(monkeypatch):
    monkeypatch.setattr(config, "SMTP_HOST", "smtp.gmail.com")
    monkeypatch.setattr(config, "SMTP_PASSWORD", "abcdefghij12345")  # 15, not an app password
    assert "15 characters" in mailer.login_advice()
    monkeypatch.setattr(config, "SMTP_PASSWORD", "abcdefghij123456")
    assert mailer.login_advice() == mailer.LOGIN_HELP
    # Google shows the code in four groups of four; that paste is the same password.
    monkeypatch.setattr(config, "SMTP_PASSWORD", "abcd efgh ijkl mnop")
    assert mailer.app_password() == "abcdefghijklmnop"
    assert mailer.login_advice() == mailer.LOGIN_HELP
    # An ordinary provider is not held to Google's fixed length or its spacing.
    monkeypatch.setattr(config, "SMTP_HOST", "mail.college.edu")
    monkeypatch.setattr(config, "SMTP_PASSWORD", "short")
    assert mailer.app_password() == "short"
    assert mailer.login_advice() == mailer.LOGIN_HELP


def test_a_hang_up_before_login_is_still_treated_as_an_outage(mail_queue, monkeypatch):
    queue, _ = mail_queue
    message_id = queue.submit(notice())["id"]
    # The same exception, but raised while connecting: nothing of the password's
    # was ever offered, so waiting it out remains the right call.
    monkeypatch.setattr(mailer, "_open_smtp",
                        raiser(smtplib.SMTPServerDisconnected("Connection unexpectedly closed")))
    report = queue.flush()
    assert report["skipped"] == "unreachable" and report["failed"] == 0
    assert row(message_id)["status"] == "queued" and row(message_id)["attempts"] == 0


def test_a_stored_error_never_contains_the_password(mail_queue, monkeypatch):
    queue, client = mail_queue
    message_id = queue.submit(notice())["id"]
    monkeypatch.setattr(client, "send_message", raiser(
        OSError(f"login {config.SMTP_USERNAME} {SMTP_PASSWORD} rejected")))
    queue.flush()
    assert SMTP_PASSWORD not in row(message_id)["last_error"]
    assert "***" in row(message_id)["last_error"]


def test_retry_requeues_a_failed_message(mail_queue):
    queue, client = mail_queue
    message_id = queue.submit(notice())["id"]
    client.failures["ada@college.edu"] = smtplib.SMTPRecipientsRefused(
        {"ada@college.edu": (550, b"user unknown")})
    queue.flush()
    assert queue.retry(message_id) is True
    assert row(message_id)["status"] == "queued"
    client.failures.clear()
    assert queue.flush()["sent"] == 1


def test_send_now_bypasses_the_outbox(mail_queue):
    queue, client = mail_queue
    assert queue.send_now(notice()) == {"ok": True, "to": "ada@college.edu"}
    assert DATABASE.one("SELECT COUNT(*) AS n FROM emails")["n"] == 0
    assert queue.send_now(notice(address="not an address"))["ok"] is False


# ------------------------------------------------------------------- reporting

def test_the_status_report_hides_the_credentials(mail_queue):
    queue, _ = mail_queue
    status = queue.status()
    assert SMTP_PASSWORD not in json.dumps(status)
    assert status["password_set"] is True and status["username_set"] is True
    assert status["configured"] is True and status["enabled"] is True
    assert status["counts"] == {"queued": 0, "sending": 0, "sent": 0, "failed": 0}
    queue.submit(notice())
    assert queue.status()["counts"]["queued"] == 1


def test_an_unconfigured_server_is_reported_rather_than_tried(no_transport):
    reset_database()
    set_setting("email_enabled", "1")
    queue = MailQueue(DATABASE)
    assert queue.configured() is False
    assert queue.flush()["skipped"] == "unconfigured"


def test_a_callable_database_is_followed_so_switching_files_is_safe(mail_queue):
    _, client = mail_queue
    queue = MailQueue(lambda: DATABASE)
    message_id = queue.submit(notice())["id"]
    assert queue.flush()["sent"] == 1
    assert row(message_id)["status"] == "sent"
    assert client.sent[0]["To"] == "ada@college.edu"


# ------------------------------------------------------------------- endpoints

def test_the_email_api_refuses_anonymous_callers(client):
    assert client.get("/api/email").status_code == 401
    assert client.put("/api/email/settings",
                      json={"enabled": True, "attach_evidence": True}).status_code == 401
    assert client.put("/api/email/connection",
                      json={"smtp_host": "smtp.test.example"}).status_code == 401
    assert client.post("/api/email/test", json={"address": "ada@college.edu"}).status_code == 401


def test_the_settings_round_trip_is_audited(admin):
    assert admin.get("/api/email").json()["status"]["configured"] is False
    admin.put("/api/email/settings", json={"enabled": True, "attach_evidence": False})
    after = admin.get("/api/email").json()["status"]
    assert after["enabled"] is True and after["attach_evidence"] is False
    actions = [entry["action"] for entry in admin.get("/api/audit").json()["rows"]]
    assert "email_settings_changed" in actions


def test_the_test_button_reports_an_unconfigured_server(admin):
    response = admin.post("/api/email/test", json={"address": "ada@college.edu"})
    assert response.status_code == 502
    assert "Settings page" in response.json()["detail"]


def test_a_scan_queues_one_message_for_the_day(admin, enrolled_student, pipeline):
    set_setting("email_enabled", "1")
    url = "/api/recognition/recognize?uniform=true"
    first = admin.post(url, files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    second = admin.post(url, files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    assert first["attendance"]["result"] == "present"
    assert first["mail"]["queued"] is True
    assert "mail" not in second  # a repeat scan never mails again
    rows = DATABASE.all("SELECT * FROM emails")
    assert len(rows) == 1 and rows[0]["to_address"] == "ada@college.edu"


def test_a_repeat_scan_mails_again_under_the_every_visit_choice(admin, enrolled_student, pipeline):
    set_setting("email_enabled", "1")
    set_setting("email_frequency", "every_visit")
    url = "/api/recognition/recognize?uniform=true"
    first = admin.post(url, files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    second = admin.post(url, files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    assert first["mail"]["queued"] is True
    # Two scans inside the same second are one visit, and a student is mailed once for it.
    assert second["mail"]["queued"] is False and second["mail"]["reason"] == "already_queued"
    time.sleep(1)
    third = admin.post(url, files={"image": ("f.jpg", jpeg(), "image/jpeg")}).json()
    assert third["attendance"]["result"] == "repeat" and third["mail"]["queued"] is True
    rows = DATABASE.all("SELECT * FROM emails ORDER BY id")
    assert len(rows) == 2
    assert all(r["purpose"].startswith("daily_attendance#") for r in rows)
    assert rows[0]["purpose"] != rows[1]["purpose"]


def test_the_frequency_choice_is_saved_and_kept(admin):
    admin.put("/api/email/settings", json={"enabled": True, "attach_evidence": True,
                                           "frequency": "every_visit"})
    assert admin.get("/api/email").json()["status"]["frequency"] == "every_visit"
    # A form that has not been refreshed must not silently put the college back to daily.
    admin.put("/api/email/settings", json={"enabled": False, "attach_evidence": True})
    assert admin.get("/api/email").json()["status"]["frequency"] == "every_visit"
    assert admin.put("/api/email/settings", json={"enabled": True, "attach_evidence": True,
                                                  "frequency": "hourly"}).status_code == 422


def test_a_student_without_an_address_is_reported(admin, enrolled_student, pipeline):
    DATABASE.execute("UPDATE students SET email='' WHERE id=?", (enrolled_student,))
    admin.post("/api/recognition/recognize?uniform=false",
               files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    response = admin.post("/api/email/send", json={"student_pk": enrolled_student})
    assert response.status_code == 400
    assert "address" in response.json()["detail"]


def test_sending_for_a_day_without_records_is_refused(admin, student):
    assert admin.post("/api/email/send",
                      json={"student_pk": student, "date": "2020-01-01"}).status_code == 404
    assert admin.post("/api/email/send", json={"student_pk": 9999}).status_code == 404


def test_a_malformed_date_is_rejected_before_it_reaches_the_query(admin, student):
    assert admin.post("/api/email/send",
                      json={"student_pk": student, "date": "yesterday"}).status_code == 422


def test_the_outbox_is_listed_for_the_dashboard(admin, enrolled_student, pipeline):
    set_setting("email_enabled", "1")
    admin.post("/api/recognition/recognize?uniform=false",
               files={"image": ("f.jpg", jpeg(), "image/jpeg")})
    listing = admin.get("/api/email").json()
    entry = listing["outbox"][0]
    assert entry["status"] == "queued" and entry["roll"] == "CSE-001"
    assert listing["status"]["counts"]["queued"] == 1
    assert admin.post(f"/api/email/outbox/{entry['id']}/retry").status_code == 409
    assert admin.post("/api/email/flush").json()["skipped"] == "unconfigured"


# --------------------------------------------------- settings saved on the machine

CONNECTION = {"smtp_host": "smtp.test.example", "smtp_port": 587, "use_starttls": True,
              "smtp_user": "kiosk@test.example", "email_from": "kiosk@test.example",
              "smtp_password": SMTP_PASSWORD}


def test_the_connection_form_is_stored_and_used(admin):
    response = admin.put("/api/email/connection",
                         json={**CONNECTION, "smtp_port": 465, "use_starttls": False})
    assert response.status_code == 200
    status = response.json()["status"]
    assert (status["host"], status["port"], status["security"]) == ("smtp.test.example", 465, "ssl")
    assert status["starttls"] is False and status["from_address"] == "kiosk@test.example"
    assert status["password_set"] and status["password_source"] == "stored"
    assert status["configured"] and status["stored"]
    assert SMTP_PASSWORD not in json.dumps(response.json())


def test_the_stored_password_is_encrypted_and_never_returned(admin):
    admin.put("/api/email/connection", json=CONNECTION)
    stored = DATABASE.setting("smtp_password")
    assert stored and SMTP_PASSWORD not in stored
    assert DATABASE.decrypt_text(stored) == SMTP_PASSWORD
    assert SMTP_PASSWORD not in json.dumps(admin.get("/api/email").json())


def test_a_blank_password_keeps_the_one_on_file(admin):
    admin.put("/api/email/connection", json=CONNECTION)
    response = admin.put("/api/email/connection",
                         json={**CONNECTION, "smtp_host": "smtp.other.example",
                               "smtp_password": ""})
    assert response.json()["status"]["host"] == "smtp.other.example"
    assert response.json()["status"]["password_set"] is True
    assert mailer.read_settings(DATABASE)["SMTP_PASSWORD"] == SMTP_PASSWORD


def test_saving_switches_the_live_settings_over(admin):
    admin.put("/api/email/connection", json=CONNECTION)
    assert (config.SMTP_HOST, config.SMTP_PASSWORD) == ("smtp.test.example", SMTP_PASSWORD)
    MailQueue(DATABASE).sync()  # what start-up and a database switch do
    assert config.SMTP_HOST == "smtp.test.example"
    admin.put("/api/email/connection",
              json={**CONNECTION, "smtp_host": "", "smtp_user": "", "email_from": "",
                    "smtp_password": ""})
    # The host has nothing stored and nothing in .env, so it goes back to unset -
    # while the password deliberately stays, because blank means "unchanged".
    assert config.SMTP_HOST == "" and config.SMTP_PASSWORD == SMTP_PASSWORD
    assert admin.get("/api/email").json()["status"]["configured"] is False


def test_the_sender_falls_back_to_the_login(admin):
    admin.put("/api/email/connection",
              json={**CONNECTION, "email_from": ""})
    assert admin.get("/api/email").json()["status"]["from_address"] == "kiosk@test.example"


def test_the_connection_change_is_audited_without_the_password(admin):
    admin.put("/api/email/connection", json=CONNECTION)
    entry = next(item for item in admin.get("/api/audit").json()["rows"]
                 if item["action"] == "email_connection_changed")
    assert "smtp.test.example:587" in entry["detail"]
    assert SMTP_PASSWORD not in entry["detail"]


@pytest.mark.parametrize("override", [
    {"smtp_host": "smtp example"},
    {"smtp_host": "smtp\r\nBcc: attacker@example.com"},
    {"smtp_host": "smtp; rm -rf"},
    {"email_from": "not an address"},
    {"smtp_user": "x" * 300},
    {"smtp_port": 0},
    {"smtp_port": 70000},
])
def test_an_impossible_mail_server_is_refused_before_it_is_stored(admin, override):
    assert admin.put("/api/email/connection",
                     json={**CONNECTION, **override}).status_code == 422
    assert DATABASE.setting("smtp_host") == ""


def test_save_and_read_settings_work_without_the_api(no_transport):
    reset_database()
    mailer.save_settings(DATABASE, {
        "SMTP_HOST": "smtp.test.example", "SMTP_PORT": "587", "SMTP_SECURITY": "starttls",
        "SMTP_USERNAME": "kiosk@test.example", "EMAIL_FROM": "", "SMTP_PASSWORD": SMTP_PASSWORD})
    values = mailer.read_settings(DATABASE)
    assert values["EMAIL_FROM"] == "kiosk@test.example"
    assert values["SMTP_PASSWORD"] == SMTP_PASSWORD
    mailer.save_settings(DATABASE, {"SMTP_PASSWORD": "", "SMTP_HOST": "smtp.other.example"})
    assert mailer.read_settings(DATABASE)["SMTP_PASSWORD"] == SMTP_PASSWORD
    assert MailQueue(DATABASE).sync()["SMTP_HOST"] == "smtp.other.example"


def test_stored_values_replace_the_environment_only_where_present():
    config.apply_email_settings({"SMTP_HOST": "mail.test", "SMTP_PORT": "465",
                                 "SMTP_SECURITY": "SSL"})
    assert (config.SMTP_HOST, config.SMTP_PORT, config.SMTP_SECURITY) == ("mail.test", 465, "ssl")
    config.apply_email_settings({"SMTP_PORT": "not a port", "SMTP_SECURITY": "tls"})
    assert (config.SMTP_PORT, config.SMTP_SECURITY) == (587, "starttls")
    config.apply_email_settings({})
    assert config.SMTP_HOST == ""

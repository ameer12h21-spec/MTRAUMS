"""E-mail notifications: the daily attendance-and-uniform message, plus the outbox
that delivers it without ever slowing the kiosk down.

The rules this module keeps:

* Scanning writes one row into the `emails` outbox and moves on. Sending happens on
  a single background thread, so a slow or unreachable mail server adds no latency
  to a student's frame, and a message that failed survives a server restart.
* One message per student per day per purpose, guarded by a UNIQUE index, so repeat
  scans, retries and restarts cannot mail the same student twice. The Delivery panel
  chooses whether that means once a day or one message per visit.
* A refused sign-in is reported as a refused sign-in. Google answers an expired app
  password by hanging up in the middle of the login instead of replying, and a queue
  that reads "server unreachable, 0 tries" forever hides the one thing the operator
  can actually fix.
* SMTP settings come from the Settings page or, wherever nothing is stored, from
  `.env` (see app/config.py). Only the six editable values are stored; the password
  is encrypted with the same key as the face templates and never leaves this
  module in a response - the dashboard only ever sees "set" or "not set".
* Text that reaches a header is flattened to one line; text that reaches the HTML
  body is escaped. An address is validated before it is used at all.
"""

from __future__ import annotations

import html
import logging
import re
import smtplib
import ssl
import threading
import time
from dataclasses import dataclass, field
import json
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage, MIMEPart
from email.utils import formataddr, formatdate, make_msgid
from typing import Callable

from . import config, evidence
from .database import Database
from .uniform import CLASS_LABELS, UNIFORM_CLASSES

log = logging.getLogger("attendance.mailer")

ADDRESS_PATTERN = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
# Anything larger is skipped rather than bounced by the mail server.
MAX_ATTACHMENT_BYTES = 8_000_000
ATTACHMENT_NAME = "uniform-scan.jpg"
ATTACHMENT_CID = "uniform-scan"

# Settings-table keys behind the editable form on the Settings page. A key that
# is missing or empty means "use .env", so an environment-only installation keeps
# working exactly as it does today.
STORED_KEYS = {
    "SMTP_HOST": "smtp_host",
    "SMTP_PORT": "smtp_port",
    "SMTP_SECURITY": "smtp_security",
    "SMTP_USERNAME": "smtp_user",
    "SMTP_PASSWORD": "smtp_password",
    "EMAIL_FROM": "email_from",
}

VERDICT_LABELS = {
    "complete": ("Uniform complete", "#1b7a43"),
    "partial": ("Uniform incomplete", "#b7791f"),
    "colour_violation": ("Wrong colour detected", "#b3261e"),
    "not_detected": ("Uniform not detected", "#b7791f"),
    "model_unavailable": ("Uniform check unavailable", "#4b5563"),
    "unknown": ("No uniform record for this visit", "#4b5563"),
}

ITEM_LABELS = {
    "present": ("Worn", "#1b7a43"),
    "wrong_colour": ("Wrong colour", "#b3261e"),
    "not_detected": ("Not seen", "#6b7280"),
}


# The outbox is unique per (student, day, purpose), so a message's purpose is also the
# rule for how often that student can be mailed. Every daily notice shares this one.
DAILY_PURPOSE = "daily_attendance"


class LoginRefused(RuntimeError):
    """The server took the connection, secured it, then hung up on the password.

    Kept apart from a network fault because the two need opposite handling: an outage is
    worth waiting out, while a refused login keeps refusing until a person changes the
    password. smtplib reports this case as a bare socket close, which is why it needs a
    name of its own.
    """


# Shown wherever a refusal reaches a human. Gmail says nothing useful on the wire, so
# the fix has to come with the error.
LOGIN_HELP = (
    "Two things do this: the saved App Password has stopped working, or Google is "
    "throttling repeated sign-ins from this machine. For Gmail sign in at "
    "myaccount.google.com, confirm 2-Step Verification is on, create a fresh "
    "16-character App Password at myaccount.google.com/apppasswords, approve any "
    "'unusual sign-in' e-mail, then paste it into Settings -> Email and save. If the "
    "password is already fresh, wait ten minutes and press Send everything queued - a "
    "throttled account releases on its own.")

COVERAGE_PHRASES = {
    "full_body": "the whole uniform was inside the camera frame",
    "three_quarter": "head to about the knees were inside the frame",
    "upper_body": "only the upper body was inside the frame, so trousers and shoes could not be judged",
}


def valid_address(value: object) -> bool:
    """True for a single plain address we are willing to mail. Display names,
    comma-separated lists and control characters are refused, not guessed."""
    if not isinstance(value, str):
        return False
    text = value.strip()
    if not text or len(text) > 160 or text != value or "\n" in text or "\r" in text:
        return False
    return bool(ADDRESS_PATTERN.match(text))


def _header(value: object, limit: int = 200) -> str:
    """One safe line for a header: flattened, no CR, no LF, capped."""
    return " ".join(str(value or "").split())[:limit]


def _escape(value: object) -> str:
    return html.escape(str(value or ""), quote=True)


def _display_time(stored: str | None) -> str:
    """The stored UTC timestamp, shown in the machine's local time."""
    if not stored:
        return "-"
    try:
        moment = datetime.fromisoformat(str(stored).replace("Z", "+00:00"))
    except ValueError:
        return _header(stored, 40)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    local = moment.astimezone()
    return f"{local:%d %B %Y} at {local:%H:%M}"


@dataclass(frozen=True)
class Notice:
    """Everything one student is told about one day."""

    address: str
    full_name: str
    student_id: str
    department: str
    send_date: str
    marked_at: str
    student_pk: int | None = None
    confidence: float | None = None
    overall: str = "unknown"
    reason: str = ""
    coverage: str = ""
    statuses: dict[str, str] = field(default_factory=dict)
    colours: dict[str, dict] = field(default_factory=dict)
    # The stored reference of the day's photo (`evidence/<name>.jpg`), not a file on
    # disk: the picture itself is a row in the same database as this message.
    attachment: str | None = None
    purpose: str = DAILY_PURPOSE
    # When this visit happened. Only used to tell one day's messages apart under the
    # every-visit choice; the daily one ignores it.
    visit_at: str = ""

    @property
    def verdict(self) -> tuple[str, str]:
        return VERDICT_LABELS.get(self.overall, VERDICT_LABELS["unknown"])

    def rows(self) -> list[tuple[str, str, str, str]]:
        """(item, verdict word, colour hex, colour seen) per required item."""
        table = []
        for name in UNIFORM_CLASSES:
            status = self.statuses.get(name, "not_detected")
            label, colour = ITEM_LABELS.get(status, (_header(status, 30), "#6b7280"))
            reading = self.colours.get(name) or {}
            seen, expected = str(reading.get("colour") or ""), str(reading.get("expected") or "")
            note = "-" if not seen else (f"{seen}, expected {expected}"
                                         if expected and seen != expected else seen)
            table.append((CLASS_LABELS.get(name, name), label, colour, note))
        return table


def subject_for(notice: Notice) -> str:
    verdict, _ = notice.verdict
    prefix = f"{config.EMAIL_SUBJECT_PREFIX} " if config.EMAIL_SUBJECT_PREFIX else ""
    return _header(f"{prefix}Attendance {_header(notice.send_date, 20)} - {verdict}", 180)


def render_text(notice: Notice) -> str:
    verdict, _ = notice.verdict
    lines = [
        f"Dear {notice.full_name or 'student'},",
        "",
        f"Your attendance for {notice.send_date} has been recorded by the face",
        "recognition kiosk, together with the uniform check taken at the same scan.",
        "",
        f"Roll number  : {notice.student_id}",
        f"Department   : {notice.department or '-'}",
        f"Marked at    : {_display_time(notice.marked_at)}",
        f"Confidence   : {'-' if notice.confidence is None else format(notice.confidence, '.2f')}",
        f"Uniform      : {verdict}",
    ]
    if notice.coverage in COVERAGE_PHRASES:
        lines.append(f"Framing      : {COVERAGE_PHRASES[notice.coverage]}")
    if notice.statuses:
        lines += ["", "Item check"]
        for item, label, _, colour_note in notice.rows():
            lines.append(f"  - {item:<24} {label:<12} {colour_note}")
    if notice.reason:
        lines += ["", f"Needs attention: {notice.reason}"]
    if notice.attachment is not None:
        lines += ["", f"The scan is attached as {ATTACHMENT_NAME}, with every detected item boxed."]
    lines += [
        "",
        "If any detail above is wrong, tell your department office.",
        "This mailbox is not monitored, so please do not reply to it.",
    ]
    if config.EMAIL_SUPPORT_ADDRESS:
        lines.append(f"Contact: {config.EMAIL_SUPPORT_ADDRESS}")
    lines += ["", f"- {config.EMAIL_ORGANISATION}"]
    return "\n".join(lines)


_CELL = "padding:8px 12px;border-bottom:1px solid #e5e7eb;font-size:14px;color:#111827;"


def render_html(notice: Notice) -> str:
    """Table-based HTML, which is what Outlook and Gmail both render correctly."""
    verdict, verdict_colour = notice.verdict
    items = "".join(
        f'<tr><td style="{_CELL}">{_escape(item)}</td>'
        f'<td style="{_CELL}color:{colour};font-weight:600">{_escape(label)}</td>'
        f'<td style="{_CELL}color:#4b5563">{_escape(note)}</td></tr>'
        for item, label, colour, note in notice.rows()
    ) or f'<tr><td style="{_CELL}color:#6b7280" colspan="3">No uniform check ran for this visit.</td></tr>'
    attention = (
        '<div style="margin:18px 0 0;padding:12px 14px;background:#fef3c7;'
        'border-left:4px solid #b7791f;border-radius:6px;font-size:14px;color:#7c4a03">'
        f'<b>Needs attention:</b> {_escape(notice.reason)}</div>'
        if notice.reason else ""
    )
    photo = (
        f'<img src="cid:{ATTACHMENT_CID}" alt="Annotated uniform scan" width="552" '
        'style="display:block;width:100%;max-width:552px;border-radius:8px;'
        'margin-top:18px;border:1px solid #e5e7eb">'
        if notice.attachment is not None else ""
    )
    cover = (
        f'<div style="margin-top:8px;font-size:13px;color:#6b7280">Framing: '
        f'{_escape(COVERAGE_PHRASES[notice.coverage])}.</div>'
        if notice.coverage in COVERAGE_PHRASES else ""
    )
    support = (
        f'<a href="mailto:{_escape(config.EMAIL_SUPPORT_ADDRESS)}" style="color:#2563eb">'
        f'{_escape(config.EMAIL_SUPPORT_ADDRESS)}</a>'
        if valid_address(config.EMAIL_SUPPORT_ADDRESS) else "your department office"
    )
    confidence = "-" if notice.confidence is None else format(notice.confidence, ".2f")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>Attendance {_escape(notice.send_date)}</title></head>
<body style="margin:0;padding:0;background:#f3f4f6">
<div style="display:none;max-height:0;overflow:hidden;opacity:0">
  Attendance recorded for {_escape(notice.send_date)}. Uniform: {_escape(verdict)}.
</div>
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background:#f3f4f6;padding:24px 0">
  <tr><td align="center">
    <table role="presentation" width="600" cellpadding="0" cellspacing="0" style="max-width:600px;
          background:#ffffff;border-radius:10px;overflow:hidden;
          font-family:'Segoe UI',Roboto,Helvetica,Arial,sans-serif;box-shadow:0 1px 3px rgba(17,24,39,.12)">
      <tr><td style="background:#111827;padding:20px 24px">
        <div style="color:#ffffff;font-size:17px;font-weight:700">{_escape(config.EMAIL_ORGANISATION)}</div>
        <div style="color:#9ca3af;font-size:13px;margin-top:3px">
          Daily attendance and uniform record</div>
      </td></tr>
      <tr><td style="padding:24px 24px 8px">
        <div style="font-size:15px;color:#111827">Dear {_escape(notice.full_name or 'student')},</div>
        <div style="font-size:14px;color:#374151;margin-top:10px;line-height:1.55">
          Your attendance for <b>{_escape(notice.send_date)}</b> has been recorded by the face
          recognition kiosk, together with the uniform check taken at the same scan.</div>
        <div style="margin-top:18px;padding:10px 14px;border-radius:8px;background:{verdict_colour};
                    color:#ffffff;font-size:15px;font-weight:600">{_escape(verdict)}</div>
        {cover}
      </td></tr>
      <tr><td style="padding:18px 24px 0">
        <table role="presentation" width="100%" cellpadding="0" cellspacing="0"
               style="border:1px solid #e5e7eb;border-radius:8px">
          <tr><th align="left" style="{_CELL}width:38%;color:#374151;font-weight:600">Roll number</th>
              <td style="{_CELL}">{_escape(notice.student_id)}</td></tr>
          <tr><th align="left" style="{_CELL}color:#374151;font-weight:600">Department</th>
              <td style="{_CELL}">{_escape(notice.department or '-')}</td></tr>
          <tr><th align="left" style="{_CELL}color:#374151;font-weight:600">Marked present at</th>
              <td style="{_CELL}">{_escape(_display_time(notice.marked_at))}</td></tr>
          <tr><th align="left" style="{_CELL}color:#374151;font-weight:600;border-bottom:none">
              Recognition confidence</th>
              <td style="{_CELL}border-bottom:none">{_escape(confidence)}</td></tr>
        </table>
      </td></tr>
      <tr><td style="padding:22px 24px 0">
        <div style="font-size:12px;font-weight:700;color:#374151;text-transform:uppercase;
                    letter-spacing:.6px">Uniform items</div>
        <table role="presentation" width="100%" cellpadding="0" cellspacing="0"
               style="border:1px solid #e5e7eb;border-radius:8px;margin-top:8px">
          <tr style="background:#f9fafb">
            <th align="left" style="{_CELL}font-size:12px;color:#6b7280;border-bottom:none">Item</th>
            <th align="left" style="{_CELL}font-size:12px;color:#6b7280;border-bottom:none">Check</th>
            <th align="left" style="{_CELL}font-size:12px;color:#6b7280;border-bottom:none">Colour seen</th>
          </tr>
          {items}
        </table>
        {attention}
        {photo}
      </td></tr>
      <tr><td style="padding:22px 24px;color:#6b7280;font-size:12px;line-height:1.6">
        Generated automatically from your scan at {_escape(_display_time(notice.marked_at))}.
        If a detail is wrong, contact {support}. This mailbox is not monitored, so please do
        not reply here.<br>Your face template is compared on the kiosk computer and never
        leaves it; this message carries only the record above.
      </td></tr>
    </table>
  </td></tr>
</table>
</body></html>"""


@dataclass(frozen=True)
class Rendered:
    """The exact bytes of one message, so a retry sends what was first written."""

    address: str
    subject: str
    text: str
    body: str
    attachment: str | None = None

    @classmethod
    def from_notice(cls, notice: Notice) -> "Rendered":
        return cls(address=_header(notice.address, 160), subject=subject_for(notice),
                   text=render_text(notice), body=render_html(notice),
                   attachment=notice.attachment)

    @classmethod
    def from_row(cls, row) -> "Rendered":
        path = row["attachment_path"] if "attachment_path" in row.keys() else None
        return cls(address=row["to_address"], subject=row["subject"], text=row["body_text"],
                   body=row["body_html"], attachment=path or None)


def build_message(database: Database, queued: Rendered) -> EmailMessage:
    message = EmailMessage()
    message["Subject"] = _header(queued.subject, 200)
    message["From"] = formataddr((_header(config.EMAIL_FROM_NAME, 120), config.EMAIL_FROM))
    message["To"] = _header(queued.address, 160)
    message["Date"] = formatdate(localtime=True)
    message["Message-ID"] = make_msgid()
    message["Auto-Submitted"] = "auto-generated"
    message["Priority"] = "3"
    message.set_content(queued.text)
    message.add_alternative(queued.body, subtype="html")
    html_part = message.get_payload()[1]
    payload = _attachment_bytes(database, queued.attachment)
    if payload is not None and isinstance(html_part, MIMEPart):
        # add_attachment() turns the HTML part into multipart/mixed and appends the
        # image; it returns nothing, so the new part has to be picked back out.
        html_part.add_attachment(payload, maintype="image", subtype="jpeg",
                                 filename=ATTACHMENT_NAME)
        part = html_part.get_payload()[-1]
        part.add_header("Content-ID", f"<{ATTACHMENT_CID}>")
        part.replace_header("Content-Disposition", f'inline; filename="{ATTACHMENT_NAME}"')
    return message


def _attachment_bytes(database: Database, reference: str | None) -> bytes | None:
    """The photo this message was written with, opened out of the database.

    Nothing is read from disk any more. A queue row that names a picture the database
    does not hold - because the photos were cleared from the console, or because the
    file came from another laptop - simply goes without one.
    """
    payload = evidence.read(database, reference) if reference else None
    return payload if payload and len(payload) <= MAX_ATTACHMENT_BYTES else None


def app_password() -> str:
    """The password as the mail server expects to be given it.

    Google shows an app password as four groups of four letters, so that is exactly what
    an operator pastes off the page - and Gmail's SMTP endpoint wants the sixteen letters
    without the spaces between them.
    """
    password = config.SMTP_PASSWORD or ""
    if "gmail" not in (config.SMTP_HOST or "").lower():
        return password
    groups = password.split()
    if len(groups) == 4 and all(len(group) == 4 for group in groups):
        return "".join(groups)
    return password


def _open_smtp():
    """Connect, secure and authenticate. Raises with a usable message on failure."""
    if not config.SMTP_HOST:
        raise RuntimeError("No mail server is set. Fill in the SMTP form on the Settings page.")
    if not config.EMAIL_FROM:
        raise RuntimeError("No sender address is set. Fill in the SMTP form on the Settings page.")
    security = config.SMTP_SECURITY
    if security not in {"starttls", "ssl", "none"}:
        raise RuntimeError(f"The mail security must be starttls, ssl or none, not {security!r}.")

    if security == "ssl":
        client: smtplib.SMTP = smtplib.SMTP_SSL(config.SMTP_HOST, config.SMTP_PORT,
                                                timeout=config.SMTP_TIMEOUT_SECONDS)
    else:
        client = smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT,
                              timeout=config.SMTP_TIMEOUT_SECONDS)
    try:
        client.ehlo()
        if security == "starttls":
            if not client.has_extn("starttls"):
                raise RuntimeError("The mail server did not offer STARTTLS.")
            client.starttls(context=ssl.create_default_context())
            client.ehlo()
        password = app_password()
        if password:
            if not config.SMTP_USERNAME:
                raise RuntimeError("A mail password is set but the username is not.")
            try:
                client.login(config.SMTP_USERNAME, password)
            except smtplib.SMTPServerDisconnected as exc:
                # The channel was open and secured, so the server is up and reachable;
                # it hung up on the password. Google does this both to a revoked app
                # password and, when throttling an account, at random - which is why it
                # is retried rather than filed as terminal the way an outright 535 is.
                # A slow link shows up as a timeout instead, and that stays an outage.
                raise LoginRefused(
                    f"The mail server accepted the connection as {config.SMTP_USERNAME} and "
                    f"then closed it while signing in ({_safe_error(exc)}).") from exc
        elif client.has_extn("sasl"):
            log.info("Sending to %s unauthenticated (no password set).", config.SMTP_HOST)
        return client
    except Exception:
        try:
            client.close()
        except Exception:
            pass
        raise


def _stamp(minutes: float = 0) -> str:
    return (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat(timespec="seconds")


def _password_shape_note() -> str:
    """Say out loud when the saved Gmail password cannot be an App Password.

    Gmail only ever issues 16-letter app passwords, and a connection cut at sign-in is
    what a mistyped or ordinary one gets - with no explanation on the wire. The length
    alone turns a mysterious refusal into one the operator can act on.
    """
    password = app_password()
    if not password or "gmail" not in (config.SMTP_HOST or "").lower():
        return ""
    if len(password) == 16 and password.isalnum():
        return ""
    return (f"The saved password is {len(config.SMTP_PASSWORD or '')} characters; a Gmail App "
            "Password is 16 letters in four groups of four, so this one is an ordinary account "
            "password or is missing a character - make a fresh one at "
            "myaccount.google.com/apppasswords, use the copy button on the code Google shows, "
            "and paste that.")


def login_advice() -> str:
    """The fix to show a human next to a refused sign-in: the shape of the saved
    password first, because that is the one thing they can check without Google."""
    return f"{_password_shape_note()} {LOGIN_HELP}".strip()


def _safe_error(exc: Exception) -> str:
    """A one-line, credential-free explanation for the outbox and the dashboard."""
    text = " ".join(str(exc).split())
    for secret in (config.SMTP_PASSWORD, config.SMTP_USERNAME):
        if secret:
            text = text.replace(secret, "***")
    return text[:200]


def read_settings(db) -> dict[str, str]:
    """The stored SMTP settings, with the password decrypted."""
    values = {name: (db.setting(key, "") or "").strip() for name, key in STORED_KEYS.items()}
    values["SMTP_PASSWORD"] = Database.decrypt_text(values["SMTP_PASSWORD"]) or ""
    if not values["EMAIL_FROM"] and values["SMTP_USERNAME"]:
        values["EMAIL_FROM"] = values["SMTP_USERNAME"]
    return values


def save_settings(db, values: dict[str, object]) -> None:
    """Write the Settings form. An empty password keeps the stored one, so the
    field can stay blank when only the host or the login changes."""
    for name, key in STORED_KEYS.items():
        if name not in values:
            continue
        stored = str(values[name] or "").strip()
        if name == "SMTP_PASSWORD":
            if not stored:
                continue
            stored = Database.encrypt_text(stored)
        db.execute("INSERT INTO settings(key, value) VALUES (?, ?) "
                   "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, stored))


def password_source(db) -> str:
    """Where the live password came from - never the password itself."""
    if (db.setting(STORED_KEYS["SMTP_PASSWORD"], "") or "").strip():
        return "stored"
    return "environment" if config.ENV_EMAIL_DEFAULTS["SMTP_PASSWORD"] else "none"


class MailQueue:
    """Writes notices into the outbox and drains it on one worker thread."""

    def __init__(self, database, sleep: Callable[[float], None] = time.sleep):
        # The dashboard can switch databases while the server runs, so a callable
        # is accepted as well as a Database; the worker then always talks to the
        # database that is actually open.
        self._database = database
        self._sleep = sleep
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None

    @property
    def db(self):
        return self._database() if callable(self._database) else self._database

    # -- configuration -------------------------------------------------------
    def sync(self) -> dict[str, str]:
        """Copy this database's stored SMTP settings over to config.

        Called at start-up, after a database switch and after the form is saved -
        the only three moments the active database changes. Nothing reads config
        while this runs, so the merge never has to be locked.
        """
        values = read_settings(self.db)
        config.apply_email_settings(values)
        return values

    def enabled(self) -> bool:
        return self.db.setting("email_enabled", "0") == "1"

    def attach_evidence(self) -> bool:
        return self.db.setting("email_attach_evidence", "1") == "1"

    def frequency(self) -> str:
        """`daily` - one message a day - or `every_visit` - one per closed session."""
        value = (self.db.setting("email_frequency", config.EMAIL_FREQUENCY) or "").strip().lower()
        return value if value in config.EMAIL_FREQUENCIES else "daily"

    def every_visit(self) -> bool:
        return self.frequency() == "every_visit"

    def configured(self) -> bool:
        return bool(config.SMTP_HOST and config.EMAIL_FROM)

    def status(self) -> dict:
        counts = {row["status"]: row["n"] for row in self.db.all(
            "SELECT status, COUNT(*) AS n FROM emails GROUP BY status")}
        last = self.db.one("SELECT id, status, to_address, subject, last_error, sent_at, attempts "
                           "FROM emails ORDER BY id DESC LIMIT 1")
        return {
            "enabled": self.enabled(),
            "attach_evidence": self.attach_evidence(),
            "frequency": self.frequency(),
            "frequencies": list(config.EMAIL_FREQUENCIES),
            "configured": self.configured(),
            "ready": self.enabled() and self.configured(),
            "host": config.SMTP_HOST,
            "port": config.SMTP_PORT,
            "security": config.SMTP_SECURITY,
            "starttls": config.SMTP_SECURITY == "starttls",
            "username": config.SMTP_USERNAME if config.SMTP_USERNAME else "",
            "username_set": bool(config.SMTP_USERNAME),
            "password_set": bool(config.SMTP_PASSWORD),
            "password_source": password_source(self.db),
            "stored": any((self.db.setting(key, "") or "").strip()
                          for key in STORED_KEYS.values()),
            "from_address": config.EMAIL_FROM,
            "from_name": config.EMAIL_FROM_NAME,
            "subject_prefix": config.EMAIL_SUBJECT_PREFIX,
            "organisation": config.EMAIL_ORGANISATION,
            "support_address": config.EMAIL_SUPPORT_ADDRESS,
            "max_attempts": config.EMAIL_MAX_ATTEMPTS,
            "counts": {key: counts.get(key, 0) for key in
                       ("queued", "sending", "sent", "failed")},
            "students_with_address": self.db.one(
                "SELECT COUNT(*) AS n FROM students WHERE active=1 AND email<>''")["n"],
            "last": dict(last) if last else None,
        }

    # -- queueing ------------------------------------------------------------
    def submit(self, notice: Notice, force: bool = False) -> dict:
        """Add today's message unless it is already there.

        How often that is allowed is the Delivery panel's frequency choice: `daily`
        keeps one row per student per day, `every_visit` files each closed session as
        its own message.

        `force` is for an administrator pressing Send: it re-renders and re-queues a
        message that has already gone out, and it ignores the master switch.
        """
        if not valid_address(notice.address):
            return {"queued": False, "reason": "no_valid_address",
                    "detail": "That address is missing or not a single valid address."}
        if not self.enabled() and not force:
            return {"queued": False, "reason": "disabled"}
        attachment = notice.attachment if (notice.attachment and self.attach_evidence()) else None
        rendered = Rendered(
            address=_header(notice.address, 160), subject=subject_for(notice),
            text=render_text(notice), body=render_html(notice),
            attachment=attachment)
        purpose = notice.purpose
        if self.every_visit() and purpose == DAILY_PURPOSE and not force:
            # The outbox is unique per student, day and purpose, so a repeat visit
            # files itself under its own stamp instead of colliding with the message
            # already sent today. A forced send keeps the plain purpose, so the
            # administrator's Send button still reuses one row per student per day.
            moment = (notice.visit_at or _stamp())[:19]
            purpose = f"{DAILY_PURPOSE}#{moment[11:].replace(':', '')}"
        existing = self.db.one(
            "SELECT id, status FROM emails WHERE IFNULL(student_id,-1)=? AND send_date=? AND purpose=?",
            (notice.student_pk if notice.student_pk is not None else -1,
             notice.send_date, purpose))
        if existing and not force:
            if existing["status"] in ("queued", "sending"):
                return {"queued": False, "reason": "already_queued", "id": existing["id"]}
            return {"queued": False, "reason": "already_sent", "id": existing["id"]}

        columns = ("to_address", "subject", "body_text", "body_html", "attachment_path",
                   "status", "attempts", "last_error", "next_attempt_at", "sent_at")
        values = (rendered.address, rendered.subject, rendered.text, rendered.body,
                  rendered.attachment,
                  "queued", 0, "", _stamp(), None)
        if existing:
            self.db.modify(
                f"UPDATE emails SET {', '.join(f'{name}=?' for name in columns)} WHERE id=?",
                (*values, existing["id"]))
            message_id = existing["id"]
        else:
            message_id = self.db.execute(
                "INSERT INTO emails(purpose, student_id, send_date, to_address, subject, body_text, "
                "body_html, attachment_path, status, next_attempt_at) "
                "VALUES (?,?,?,?,?,?,?,?, 'queued', ?)",
                (purpose, notice.student_pk, notice.send_date, *values[:5], _stamp()))
        self.request_send()
        return {"queued": True, "id": message_id, "attachment": bool(rendered.attachment)}

    # -- sending -------------------------------------------------------------
    def start(self) -> None:
        if self._worker is not None:
            return
        self._stop.clear()
        self._worker = threading.Thread(target=self._loop, name="mailer", daemon=True)
        self._worker.start()

    def stop(self, join_seconds: float = 10.0) -> None:
        worker, self._worker = self._worker, None
        self._stop.set()
        self._wake.set()
        if worker is not None and worker.is_alive():
            worker.join(timeout=join_seconds)

    def _loop(self) -> None:
        while not self._stop.is_set():
            # A timeout as well as the event: a retry scheduled while we were
            # waiting still goes out without anyone having to touch it.
            self._wake.wait(timeout=60)
            self._wake.clear()
            if self._stop.is_set():
                break
            try:
                self.flush()
            except Exception as exc:  # one bad row must not kill the thread
                log.warning("Mailer loop error: %s", exc)
                self._sleep(5)

    def request_send(self) -> None:
        self._wake.set()

    def flush(self, limit: int = 10, force: bool = False) -> dict:
        """Attempt every due message; with `force`, every queued one whatever it is waiting for."""
        # One database per drain: an administrator may switch files while this
        # runs, and a message must never be half-written into the other database.
        db = self.db
        if not self.enabled():
            return {"sent": 0, "failed": 0, "skipped": "disabled", "reason": ""}
        if not self.configured():
            return {"sent": 0, "failed": 0, "skipped": "unconfigured",
                    "reason": "the mail server or sender address is not set"}
        # The button on the Delivery panel means "now", so it ignores the back-off the
        # background worker obeys. Each message still spends a try, so hammering it
        # cannot send a bad password more often than the retries allowed.
        stamp = _stamp()
        due = db.all(
            "SELECT * FROM emails WHERE status='queued' "
            + ("" if force else "AND next_attempt_at<=? ")
            + "ORDER BY id LIMIT ?", ((stamp,) if not force else ()) + (max(1, min(limit, 50)),))
        report = {"sent": 0, "failed": 0, "skipped": "", "reason": ""}
        if not due:
            # Pressing the button inside a back-off window used to answer "0 sent, 0
            # failed", which reads as a broken button rather than a scheduled retry.
            waiting = db.one("SELECT MIN(next_attempt_at) AS due_at FROM emails "
                             "WHERE status='queued'")
            if waiting and waiting["due_at"]:
                report.update(skipped="waiting",
                              reason=f"the next attempt is at {waiting['due_at'][11:16]}, "
                                     "so nothing was tried yet")
            return report

        client = None
        try:
            client = _open_smtp()
        except smtplib.SMTPAuthenticationError as exc:
            # Logging in is part of connecting, so a bad password surfaces here - and
            # every due message is failed rather than retried, because repeating a
            # wrong password is how a mail account gets locked.
            reason = f"login rejected: {_safe_error(exc)}"[:240]
            for row in due:
                db.modify("UPDATE emails SET status='failed', last_error=? "
                          "WHERE id=? AND status='queued'", (reason, row["id"]))
            report.update(failed=len(due), skipped="login", reason=reason, hint=login_advice())
            log.warning("Mail login rejected: %s", reason)
            return report
        except LoginRefused as exc:
            # Cut off mid-sign-in. That is sometimes a dead password and sometimes a
            # server having a bad minute, so each message spends one try and waits,
            # and only goes to `failed` once the retries are used up.
            reason = f"login interrupted: {_safe_error(exc)}"[:240]
            waiting = sum(1 for row in due
                          if self._spend_try(db, row["id"], reason) == "queued")
            report.update(failed=len(due) - waiting, waiting=waiting,
                          reason=reason, hint=login_advice())
            if waiting:
                report["skipped"] = "login"
            log.warning("Mail sign-in interrupted for %d message(s): %s", len(due), reason)
            return report
        except Exception as exc:
            reason = _safe_error(exc)
            for row in due:  # nothing was tried, so do not spend an attempt
                db.modify("UPDATE emails SET last_error=? WHERE id=? AND status='queued'",
                          (reason, row["id"]))
            report["skipped"] = "unreachable"
            report["reason"] = reason
            log.warning("Mail server unreachable: %s", reason)
            return report

        try:
            for row in due:
                claimed = db.modify(
                    "UPDATE emails SET status='sending', attempts=attempts+1 "
                    "WHERE id=? AND status='queued'", (row["id"],))
                if not claimed:
                    continue  # a concurrent drain owns this row
                try:
                    client.send_message(build_message(db, Rendered.from_row(row)))
                    db.modify("UPDATE emails SET status='sent', last_error='', sent_at=? WHERE id=?",
                              (_stamp(), row["id"]))
                    report["sent"] += 1
                except smtplib.SMTPRecipientsRefused as exc:
                    self._fail(db, row["id"], f"refused: {_safe_error(exc)}", final=True)
                    report["failed"] += 1
                except Exception as exc:
                    self._fail(db, row["id"], _safe_error(exc), final=False)
                    report["failed"] += 1
        finally:
            try:
                client.quit()
            except Exception:
                try:
                    client.close()
                except Exception:
                    pass
        if report["sent"] or report["failed"]:
            log.info("Mail queue: %d sent, %d failed", report["sent"], report["failed"])
        return report

    def _fail(self, db, message_id: int, error: str, final: bool) -> None:
        row = db.one("SELECT attempts FROM emails WHERE id=?", (message_id,))
        attempts = (row or {"attempts": config.EMAIL_MAX_ATTEMPTS})["attempts"]
        if final or attempts >= config.EMAIL_MAX_ATTEMPTS:
            db.modify("UPDATE emails SET status='failed', last_error=? WHERE id=?",
                      (error, message_id))
            return
        delay = min(240.0, 5 * (2 ** max(0, attempts - 1)))
        db.modify("UPDATE emails SET status='queued', last_error=?, next_attempt_at=? WHERE id=?",
                  (error, _stamp(delay), message_id))

    def _spend_try(self, db, message_id: int, error: str) -> str:
        """Charge one attempt to a message the server never took, then wait for the next.

        `_fail` counts the attempt when a row is claimed for sending, which a sign-in
        that was cut short never reaches; without this the queue would retry a refused
        login once a minute for as long as the server is up.
        """
        attempts = (db.one("SELECT attempts FROM emails WHERE id=?", (message_id,))
                    or {"attempts": config.EMAIL_MAX_ATTEMPTS})["attempts"] + 1
        if attempts >= config.EMAIL_MAX_ATTEMPTS:
            db.modify("UPDATE emails SET status='failed', attempts=?, last_error=? WHERE id=?",
                      (attempts, error, message_id))
            return "failed"
        db.modify("UPDATE emails SET attempts=?, last_error=?, next_attempt_at=? WHERE id=?",
                  (attempts, error, _stamp(min(240.0, 5 * (2 ** (attempts - 1)))), message_id))
        return "queued"

    # -- reading and maintenance --------------------------------------------
    def outbox(self, limit: int = 50) -> list[dict]:
        rows = self.db.all(
            "SELECT e.id, e.purpose, e.send_date, e.to_address, e.subject, e.status, e.attempts, "
            "e.last_error, e.queued_at, e.sent_at, e.attachment_path, s.student_id AS roll, "
            "s.full_name FROM emails e LEFT JOIN students s ON s.id=e.student_id "
            "ORDER BY e.id DESC LIMIT ?", (max(1, min(limit, 200)),))
        return [dict(row) for row in rows]

    def retry(self, message_id: int) -> bool:
        changed = self.db.modify(
            "UPDATE emails SET status='queued', attempts=0, last_error='', next_attempt_at=? "
            "WHERE id=? AND status IN ('failed','sending')", (_stamp(), message_id))
        if changed:
            self.request_send()
        return bool(changed)

    def send_now(self, notice: Notice) -> dict:
        """One synchronous send, used by the Settings page test button."""
        if not self.configured():
            return {"ok": False, "error": "SMTP is not configured: set the mail server "
                                          "and sender address on the Settings page."}
        if not valid_address(notice.address):
            return {"ok": False, "error": "That is not a single valid e-mail address."}
        try:
            client = _open_smtp()
        except (LoginRefused, smtplib.SMTPAuthenticationError) as exc:
            return {"ok": False, "stage": "login", "error": _safe_error(exc), "hint": login_advice()}
        except Exception as exc:
            return {"ok": False, "stage": "connect", "error": _safe_error(exc)}
        try:
            client.send_message(build_message(self.db, Rendered.from_notice(notice)))
            client.quit()
            return {"ok": True, "to": notice.address}
        except Exception as exc:
            try:
                client.close()
            except Exception:
                pass
            return {"ok": False, "stage": "send", "error": _safe_error(exc)}


def sample_notice(address: str, recipient: str = "Test Recipient") -> Notice:
    """A fully populated example message, so the test button shows the real layout."""
    statuses = {item: "present" for item in UNIFORM_CLASSES}
    statuses["black_shoes"] = "not_detected"
    colours = {
        "uniform_shirt": {"colour": "blue", "expected": "blue", "ok": True},
        "uniform_pants": {"colour": "black", "expected": "black", "ok": True},
        "tie": {"colour": "red", "expected": "red", "ok": True},
        "college_logo_badge": {"colour": "blue", "expected": "blue", "ok": True},
        "department_year_badge": {"colour": "yellow", "expected": "yellow", "ok": True},
    }
    return Notice(address=address, full_name=recipient, student_id="TEST001",
                  department="Mechatronics",
                  send_date=datetime.now().date().isoformat(),
                  marked_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  confidence=0.71, overall="partial",
                  reason="not detected: Black shoes", coverage="three_quarter",
                  statuses=statuses, colours=colours, purpose="connection_test")


def parse_statuses(row) -> dict[str, str]:
    """The six per-item columns of a uniform_records row, keyed by class name."""
    return {name: row[f"{name}_status"] for name in UNIFORM_CLASSES}


def parse_colours(row) -> dict[str, dict]:
    try:
        decoded = json.loads(row["colour_json"] or "{}")
    except (TypeError, ValueError):
        return {}
    return decoded if isinstance(decoded, dict) else {}

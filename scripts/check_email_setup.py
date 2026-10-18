r"""Say which step of the e-mail path fails, instead of "Connection unexpectedly closed".

A mail server can refuse an operator for several unrelated reasons - the port is blocked
by the network, the certificate will not verify, the password has stopped working - and
the queue's single error string cannot tell them apart. This walks the steps one at a
time, times each one, and stops at the first that fails with what to do about it.

    .venv\Scripts\python.exe scripts\check_email_setup.py
    .venv\Scripts\python.exe scripts\check_email_setup.py --database attendance.db
    .venv\Scripts\python.exe scripts\check_email_setup.py --to you@example.com
    .venv\Scripts\python.exe scripts\check_email_setup.py --json

Nothing printed here reveals the password. --to is the only step that sends anything, and
it sends one message to the address you type.

Exit codes: 0 every step passed, 1 a step failed, 2 the settings themselves are unusable.
"""

from __future__ import annotations

import argparse
import json
import smtplib
import socket
import ssl
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, mailer  # noqa: E402
from app.database import Database  # noqa: E402

OK, BAD, SKIP = "ok", "FAIL", "skip"
MARKS = {OK: "[ ok ]", BAD: "[FAIL]", SKIP: "[skip]"}


def open_database(name: str) -> Database:
    """The database the server is using, unless one is named on the command line."""
    if not name:
        from app.main import configured_database_path
        return Database(configured_database_path())
    candidate = Path(name)
    if not candidate.is_absolute():
        candidate = config.DATABASES_DIR / Path(name).name
    if not candidate.is_file():
        raise SystemExit(f"No database at {candidate}")
    return Database(candidate)


class Report:
    def __init__(self) -> None:
        self.steps: list[dict] = []

    def add(self, step: str, state: str, detail: str, fix: str = "") -> None:
        self.steps.append({"step": step, "state": state, "detail": detail, "fix": fix})

    @property
    def failed(self) -> bool:
        return any(entry["state"] == BAD for entry in self.steps)

    def show(self) -> None:
        for entry in self.steps:
            print(f"{MARKS[entry['state']]} {entry['step']:<12} {entry['detail']}")
            if entry["fix"]:
                print(f"        -> {entry['fix']}")


def resolve(report: Report, host: str, port: int) -> list[tuple[int, str]]:
    started = time.time()
    try:
        rows = sorted({(family, sockaddr[0]) for family, _, _, _, sockaddr
                       in socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)})
    except OSError as exc:
        report.add("DNS", BAD, str(exc), "The mail server name cannot be resolved: check the "
                                         "internet connection, then correct the SMTP host.")
        return []
    report.add("DNS", OK, f"{host} -> " + ", ".join(
        f"{ip} ({'IPv6' if family == socket.AF_INET6 else 'IPv4'})" for family, ip in rows)
        + f" in {time.time() - started:.2f}s")
    return rows


def check_tcp(report: Report, port: int, rows: list[tuple[int, str]]) -> None:
    for family, ip in rows:
        started = time.time()
        try:
            with socket.socket(family, socket.SOCK_STREAM) as sock:
                sock.settimeout(float(config.SMTP_TIMEOUT_SECONDS))
                sock.connect((ip, port))
                greeting = sock.recv(300)
        except Exception as exc:
            report.add("TCP", BAD, f"{ip}:{port} after {time.time() - started:.2f}s: "
                                   f"{type(exc).__name__}: {exc}",
                       "Nothing reached the mail server on that address. Port 25 is blocked by "
                       "most home routers and ISPs: use 587 with STARTTLS, or 465 with SSL. An "
                       "antivirus 'e-mail scanner' can also be the thing that refuses it.")
            continue
        report.add("TCP", OK, f"{ip}:{port} opened in {time.time() - started:.2f}s; the server "
                              f"said {greeting.decode(errors='replace').strip()!r}")
        return


def check_session(report: Report, security: str) -> None:
    """The same handshake the mailer performs, one call at a time."""
    host, port = config.SMTP_HOST, config.SMTP_PORT
    timeout = config.SMTP_TIMEOUT_SECONDS
    client = None
    try:
        started = time.time()
        client = (smtplib.SMTP_SSL(host, port, context=ssl.create_default_context(), timeout=timeout)
                  if security == "ssl" else smtplib.SMTP(host, port, timeout=timeout))
        report.add("connect", OK, f"{host}:{port} in {time.time() - started:.2f}s ({security})")
        code, message = client.ehlo()
        report.add("EHLO", OK if code == 250 else BAD,
                   f"{code} " + " ".join(message.decode(errors="replace").split("\n")[1:])[:140])
        if security == "starttls":
            if not client.has_extn("starttls"):
                report.add("STARTTLS", BAD, "the server did not offer STARTTLS",
                           "This server wants SSL/implicit TLS - set the port to 465 and turn "
                           "'Use STARTTLS' off on the Settings page.")
                return
            started = time.time()
            client.starttls(context=ssl.create_default_context())
            report.add("STARTTLS", OK, f"secured in {time.time() - started:.2f}s, "
                                       f"{getattr(client.sock, 'version', lambda: '')()}")
            code, message = client.ehlo()
            if code != 250:
                report.add("EHLO after TLS", BAD, str(code))
                return
        mechanisms = client.esmtp_features.get("auth", "")
        report.add("AUTH", OK if mechanisms else SKIP,
                   f"offered: {mechanisms}" if mechanisms
                   else "the server advertises no sign-in method and no password is needed")
        if not config.SMTP_PASSWORD:
            report.add("sign-in", SKIP, "no password is stored, so there is nothing to sign in with",
                       "Enter the App Password on Settings -> Email.")
            return
        started = time.time()
        try:
            client.login(config.SMTP_USERNAME, config.SMTP_PASSWORD)
        except smtplib.SMTPServerDisconnected as exc:
            report.add("sign-in", BAD, "the server closed the connection the moment the password "
                                       f"was offered ({exc})", mailer.LOGIN_HELP)
            return
        except smtplib.SMTPAuthenticationError as exc:
            report.add("sign-in", BAD, mailer._safe_error(exc), mailer.LOGIN_HELP)
            return
        report.add("sign-in", OK, f"{config.SMTP_USERNAME} accepted in "
                                  f"{time.time() - started:.2f}s")
    except Exception as exc:
        report.add("handshake", BAD, f"{type(exc).__name__}: {mailer._safe_error(exc)}",
                   "A certificate error here means the network is intercepting the connection - "
                   "a captive portal (hotel/college Wi-Fi sign-in page) or a filtering proxy. "
                   "Open that page in a browser, sign in, and run this again.")


def check_send(report: Report, queue: mailer.MailQueue, address: str) -> None:
    result = queue.send_now(mailer.sample_notice(address, "MTRAUMS diagnostics"))
    if result.get("ok"):
        report.add("send", OK, f"one sample message was accepted for {address}")
    else:
        report.add("send", BAD, result.get("error", "unknown"), result.get("hint", ""))


def finish(report: Report, settings: dict, as_json: bool) -> int:
    if as_json:
        print(json.dumps({"settings": settings, "steps": report.steps,
                          "passed": not report.failed}, indent=2))
    else:
        print()
        report.show()
        print()
        if report.failed:
            print("Result: e-mail is NOT flowing. Fix the step above and run this again.")
        else:
            print("Result: the mail server is reachable and the sign-in works.")
            if settings["queued"] and not settings["sending_enabled"]:
                print("The queue still holds waiting messages because delivery is switched off "
                      "in Settings -> Delivery.")
    return 1 if report.failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", default="", help="name or path of the .db holding the "
                        "stored SMTP settings; defaults to the one the server is using")
    parser.add_argument("--to", default="", help="also send one real test message to this address")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()

    db = open_database(args.database)
    config.apply_email_settings(mailer.read_settings(db))
    queue = mailer.MailQueue(db)
    counts = {row["status"]: row["n"] for row in
              db.all("SELECT status, COUNT(*) AS n FROM emails GROUP BY status")}
    settings = {
        "database": str(db.path),
        "host": config.SMTP_HOST, "port": config.SMTP_PORT, "security": config.SMTP_SECURITY,
        "username": config.SMTP_USERNAME, "from_address": config.EMAIL_FROM,
        "password": mailer.password_source(db),
        "sending_enabled": queue.enabled(), "attach_evidence": queue.attach_evidence(),
        "queued": counts.get("queued", 0), "failed": counts.get("failed", 0),
        "sent": counts.get("sent", 0),
    }

    print("MTRAUMS e-mail diagnostics")
    print(f"database : {settings['database']}")
    print(f"settings : {settings['host'] or '-'}:{settings['port']} {settings['security']}, "
          f"login {settings['username'] or '-'}, sender {settings['from_address'] or '-'}, "
          f"password {settings['password']}")
    enabled = "ON" if settings["sending_enabled"] else "OFF"
    print(f"delivery : sending is {enabled}; outbox has {settings['queued']} queued, "
          f"{settings['failed']} failed, {settings['sent']} sent")

    if not settings["host"] or not settings["from_address"]:
        print("The mail server or the sender address is not set. Fill in the SMTP form on "
              "Dashboard -> Settings -> Email and run this again.")
        return 2

    report = Report()
    if not settings["sending_enabled"]:
        report.add("delivery", SKIP, "delivery is switched off, so the kiosk queue will not drain",
                   "Turn on 'Send the daily uniform e-mail automatically' in Settings -> Delivery "
                   "when ready. This test sends anyway, because it is the one message you asked for.")

    rows = resolve(report, settings["host"], settings["port"])
    if not report.failed:
        check_tcp(report, settings["port"], rows)
    if not report.failed:
        check_session(report, settings["security"])
    if args.to and not report.failed:
        check_send(report, queue, args.to)
    return finish(report, settings, args.json)


if __name__ == "__main__":
    raise SystemExit(main())

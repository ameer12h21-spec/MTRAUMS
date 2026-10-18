"""One student at a time: the kiosk's session lock and its cross-frame verdict.

A single camera frame cannot see a whole uniform. Frame the face comfortably and the
shoes fall out of shot; step back far enough for the shoes and the badge becomes a
few unreadable pixels. Judging one lucky frame is what made the kiosk report "what it
saw in one picture", so the kiosk now locks onto the student it recognised and builds
their verdict from every frame that follows: an item once seen stays seen, the checklist
only closes when the uniform has actually been judged, and the closed verdict is what
gets saved and mailed. A student who walks away mid-check keeps what the camera managed
to see: the lock survives a few empty frames and then closes with that partial answer.
An item keeps the box the camera last had on it for the whole session, so the overlay can
show what is already settled while the card asks the student to turn and show what is not.

The lock also settles the queue. While a session is open every other face in shot is
ignored, so two students in front of the camera cannot split one record between them,
and the clothing is always graded against the locked student's own face box.

This module keeps the arithmetic; the caller owns the writes through `save`, `mail` and
`audit`, so nothing here touches the database or SMTP.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .uniform import COVERAGE_RANK, STATUS_RANK, CLASS_LABELS, COLOUR_RULES, UNIFORM_CLASSES
from .uniform import LOWER_BODY_CLASSES
from .uniform import reason_of as uniform_reason_of

log = logging.getLogger("attendance.kiosk_session")

PRESENT = "present"
WRONG_COLOUR = "wrong_colour"
NOT_DETECTED = "not_detected"

PHASE_CHECKING = "checking"
PHASE_COMPLETE = "complete"
PHASE_NON_UNIFORM = "non_uniform"
PHASE_INCOMPLETE = "incomplete"

# Frames that have to read the same item in the wrong colour before the session treats
# it as a violation. A tie sampled through a shaft of sunlight is one frame's worth of
# evidence, and telling a student their uniform is wrong on that basis is worse than
# asking for a second look.
COLOUR_STRIKES = 2

# The session's phase translated into the words the records, e-mails and dashboard
# already use, so a closed session looks the same as any other uniform row.
_OVERALL = {PHASE_COMPLETE: "complete", PHASE_NON_UNIFORM: "colour_violation"}


@dataclass(frozen=True)
class Limits:
    """How long a session lives, in seconds."""

    seconds: float = 30.0
    hold_seconds: float = 4.0
    reset_seconds: float = 3.0

    def __post_init__(self) -> None:
        # Clamped rather than trusted: the settings table is hand-edited, and a hold of
        # zero would drop the student the moment the detector blinked.
        object.__setattr__(self, "seconds", min(max(self.seconds, 5.0), 300.0))
        object.__setattr__(self, "hold_seconds", min(max(self.hold_seconds, 1.0), 20.0))
        object.__setattr__(self, "reset_seconds", min(max(self.reset_seconds, 1.0), 20.0))


@dataclass
class Verdict:
    """What the session concluded, in the shape `uniform_records` stores."""

    row_id: int
    phase: str
    overall_status: str
    statuses: dict[str, str]
    confidence: dict[str, float]
    colours: dict[str, dict[str, Any]]
    coverage: str
    evidence: bytes | None
    seen: list[str]
    pending: list[str]


@dataclass
class _Item:
    status: str = NOT_DETECTED
    confidence: float = 0.0
    colour: str = ""
    note: str = ""
    strikes: int = 0
    # Where the camera last had this garment, in normalised frame coordinates, and the
    # session clock at that moment. A student who turns away to show their shoes loses
    # the badge from shot, so the box has to outlive the frame it came from - that is
    # what tells them the badge is already done and they only owe the camera the shoes.
    box: list[float] | None = None
    seen_at: float = 0.0
    color: list[int] | None = None

    @property
    def judged(self) -> bool:
        return self.status == PRESENT or (self.status == WRONG_COLOUR
                                         and self.strikes >= COLOUR_STRIKES)


@dataclass
class _Session:
    row_id: int
    student_id: str
    full_name: str
    first_name: str
    similarity: float
    started: float
    last_seen: float
    coverage: str = "unknown"
    not_worn: list[str] = field(default_factory=list)
    attendance: dict[str, Any] = field(default_factory=dict)
    items: dict[str, _Item] = field(default_factory=lambda: {name: _Item() for name in UNIFORM_CLASSES})
    evidence: bytes | None = None
    evidence_shown: int = 0

    @property
    def seen(self) -> list[str]:
        return [name for name in UNIFORM_CLASSES if self.items[name].judged]

    @property
    def pending(self) -> list[str]:
        return [name for name in UNIFORM_CLASSES if not self.items[name].judged]

    @property
    def violations(self) -> list[str]:
        return [self.items[name].note for name in UNIFORM_CLASSES
                if self.items[name].judged and self.items[name].status == WRONG_COLOUR]


def _first_name(full_name: str) -> str:
    return (full_name.split() or ["there"])[0]


class KioskSessionManager:
    """The kiosk's one-open-session-at-a-time state machine.

    `update` is called once per analysed frame - including frames with nobody in them,
    which is how a student walking away is noticed. It returns the block the browser
    draws from, and it is the only place a session is saved or mailed.
    """

    def __init__(self, *, save: Callable[[Verdict], None],
                 mail: Callable[[int], dict[str, Any]],
                 audit: Callable[[str, str], None],
                 limits: Callable[[], Limits],
                 mark: Callable[[int, float], dict[str, Any]]) -> None:
        self._save = save
        self._mail = mail
        self._audit = audit
        self._limits = limits
        self._mark = mark
        self._guard = threading.Lock()
        self._session: _Session | None = None
        self._cooldown_until = 0.0
        self._closed: dict[str, Any] | None = None

    def locked_row(self) -> int | None:
        """The student whose clothing this frame should be graded against."""
        with self._guard:
            return self._session.row_id if self._session is not None else None

    def reset(self) -> None:
        """Forget the open session without saving it - used when a stream restarts."""
        with self._guard:
            self._session = None
            self._cooldown_until = 0.0
            self._closed = None

    def update(self, matched: list[dict[str, Any]], uniform: dict[str, Any] | None,
               evidence: bytes | None = None, now: float | None = None) -> dict[str, Any] | None:
        clock = time.monotonic() if now is None else now
        limits = self._limits()
        with self._guard:
            session = self._session
            if session is None:
                if clock < self._cooldown_until:
                    # The finished card stays up for a moment, so the student sees the
                    # answer and the camera does not hand them a second session.
                    return self._closed
                session = self._start(matched, clock)
                if session is None:
                    self._closed = None
                    return None
                self._session = session
                # Attendance is written once, when the lock is taken - not on every
                # frame the student stands there.
                session.attendance = self._mark(session.row_id, session.similarity)

            # The frame that opened the session is absorbed here too, so a student is
            # never judged on two frames at once.
            entry = next((face for face in matched
                          if (face.get("match") or {}).get("row_id") == session.row_id), None)
            if entry is not None:
                session.last_seen = clock
                session.similarity = max(session.similarity,
                                         float((entry.get("match") or {}).get("similarity") or 0.0))
                self._absorb(session, uniform, evidence, clock)

            phase = self._phase(session, clock, limits)
            if phase != PHASE_CHECKING:
                return self._close(session, phase, clock, limits)
            return self._payload(session, phase, clock, limits)

    # ------------------------------------------------------------------ internals
    def _start(self, matched: list[dict[str, Any]], clock: float) -> _Session | None:
        """Open a session on the best-matching face in shot, if there is one."""
        best = None
        for face in matched:
            entry = face.get("match") or {}
            if not entry.get("row_id"):
                continue
            if best is None or float(entry.get("similarity") or 0) > float(best.get("similarity") or 0):
                best = entry
        if best is None:
            return None
        full_name = str(best.get("full_name") or "")
        return _Session(row_id=int(best["row_id"]), student_id=str(best.get("student_id") or ""),
                        full_name=full_name, first_name=_first_name(full_name),
                        similarity=float(best.get("similarity") or 0.0),
                        started=clock, last_seen=clock)

    def _absorb(self, session: _Session, uniform: dict[str, Any] | None,
                evidence: bytes | None, clock: float) -> None:
        """Fold one frame's readings into the session. Nothing ever moves backwards."""
        if not uniform or not uniform.get("statuses"):
            return
        coverage = str(uniform.get("coverage") or "unknown")
        if COVERAGE_RANK.get(coverage, 0) > COVERAGE_RANK.get(session.coverage, 0):
            session.coverage = coverage
        session.not_worn = list(uniform.get("not_worn") or [])

        readings = {item.get("class"): item for item in uniform.get("items") or []
                    if item.get("class") in session.items}
        confidences = uniform.get("confidence") or {}
        for name, status in (uniform.get("statuses") or {}).items():
            item = session.items.get(name)
            if item is None or status == NOT_DETECTED:
                continue
            reading = readings.get(name) or {}
            self._lock_box(item, reading, clock)
            if status == WRONG_COLOUR:
                item.strikes += 1
                item.colour = str((reading.get("colour") or {}).get("colour") or item.colour)
                item.note = str(reading.get("note") or item.note)
                if item.strikes >= COLOUR_STRIKES and STATUS_RANK[WRONG_COLOUR] > STATUS_RANK[item.status]:
                    item.status = WRONG_COLOUR
                continue
            if item.status == WRONG_COLOUR and item.strikes >= COLOUR_STRIKES:
                continue  # a concluded violation is not talked away by one friendly frame
            item.status = PRESENT
            item.confidence = max(item.confidence, float(confidences.get(name) or 0.0))

        if evidence is not None:
            shown = sum(1 for value in (uniform.get("statuses") or {}).values() if value == PRESENT)
            if shown > session.evidence_shown:
                session.evidence_shown, session.evidence = shown, evidence

    @staticmethod
    def _lock_box(item: _Item, reading: dict[str, Any], clock: float) -> None:
        """Keep the box this frame had on the item, as long as the item is on the body."""
        box = reading.get("normalized")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return
        if reading.get("worn") is False:
            return
        item.box, item.seen_at = [float(value) for value in box], clock
        color = reading.get("color")
        if isinstance(color, (list, tuple)) and len(color) == 3:
            item.color = [int(value) for value in color]

    def _phase(self, session: _Session, clock: float, limits: Limits) -> str:
        # A confirmed colour violation already answers the question, so the student is
        # not kept standing there while the camera looks for the rest of the uniform.
        if session.violations:
            return PHASE_NON_UNIFORM
        if not session.pending:
            return PHASE_COMPLETE
        # The student left, or stood there long enough that whatever the camera could
        # not see is not going to appear. Either way the gathered evidence is the answer.
        if clock - session.last_seen > limits.hold_seconds:
            return PHASE_INCOMPLETE
        if clock - session.started > limits.seconds:
            return PHASE_INCOMPLETE
        return PHASE_CHECKING

    def _close(self, session: _Session, phase: str, clock: float,
               limits: Limits) -> dict[str, Any]:
        verdict = self._verdict(session, phase)
        row_id = session.row_id
        payload = self._payload(session, phase, clock, limits, verdict=verdict)
        self._session = None
        self._cooldown_until = clock + limits.reset_seconds
        try:
            self._save(verdict)
            payload["saved"] = True
        except Exception:
            log.exception("Could not store the session record for student %s", row_id)
        mail = self._mail(row_id)
        payload["mail"] = mail
        payload["final"] = True
        self._closed = payload
        self._audit(phase, f"{session.student_id or row_id}:{verdict.overall_status}")
        return payload

    def _verdict(self, session: _Session, phase: str) -> Verdict:
        statuses = {name: (item.status if item.judged else NOT_DETECTED)
                    for name, item in session.items.items()}
        colours = {name: {"colour": item.colour,
                          "expected": COLOUR_RULES[name].expected if name in COLOUR_RULES else "",
                          "ok": item.status == PRESENT}
                   for name, item in session.items.items() if item.colour}
        overall = _OVERALL.get(phase) or ("partial" if session.seen else NOT_DETECTED)
        return Verdict(
            row_id=session.row_id, phase=phase, overall_status=overall, statuses=statuses,
            confidence={name: round(item.confidence, 3) for name, item in session.items.items()
                        if item.confidence},
            colours=colours, coverage=session.coverage,
            evidence=session.evidence,
            seen=session.seen, pending=session.pending)

    @staticmethod
    def _reason(session: _Session, phase: str) -> str:
        """The session's own words, mirroring the uniform module's vocabulary."""
        if phase == PHASE_COMPLETE:
            return ""
        missing = [CLASS_LABELS[name] for name in session.pending
                   if session.items[name].status != WRONG_COLOUR]
        colour_issues = [session.items[name].note for name in UNIFORM_CLASSES
                         if session.items[name].status == WRONG_COLOUR and session.items[name].note]
        return uniform_reason_of(missing, colour_issues, session.not_worn,
                                 partial_framing=session.coverage != "full_body")

    def _boxes(self, session: _Session, clock: float) -> dict[str, Any]:
        """Every item the camera has had a lock on, with where it last saw it.

        The browser draws these for the whole session, not just the frames that happen
        to show the garment, so what is already settled stays visible while the
        student is asked to turn and show the rest. An item read in the wrong colour
        once is still shown - with the same box the frame put on it - because the
        student needs to see what the camera is looking at twice.
        """
        return {name: {"label": CLASS_LABELS.get(name, name), "box": item.box,
                       "status": item.status if item.judged else "checking",
                       "color": item.color or [255, 255, 255],
                       "note": item.note, "age": round(max(0.0, clock - item.seen_at), 1)}
                for name, item in session.items.items()
                if item.box is not None and (item.judged or item.strikes)}

    @staticmethod
    def _hint(session: _Session, phase: str) -> str:
        """The one thing the student should do next, in the words the card shows."""
        if phase != PHASE_CHECKING or not session.pending:
            return ""
        lower = [CLASS_LABELS[name].lower() for name in session.pending
                 if name in LOWER_BODY_CLASSES]
        if lower and session.coverage != "full_body":
            return "Step back so the camera sees your " + " and ".join(lower)
        labels = [CLASS_LABELS[name].lower() for name in session.pending]
        if len(labels) > 3:
            return "Now show your " + ", ".join(labels[:3]) + ", and the rest in turn"
        if len(labels) > 1:
            return "Now show your " + ", ".join(labels[:-1]) + " and " + labels[-1]
        return "Now show your " + labels[0]

    def _payload(self, session: _Session, phase: str, clock: float, limits: Limits,
                 *, verdict: Verdict | None = None) -> dict[str, Any]:
        statuses = {name: (item.status if item.judged else NOT_DETECTED)
                    for name, item in session.items.items()}
        done = phase != PHASE_CHECKING
        return {
            "phase": phase,
            "locked": True,
            "final": done,
            "student": {"row_id": session.row_id, "student_id": session.student_id,
                        "full_name": session.full_name, "first_name": session.first_name},
            "similarity": round(session.similarity, 3),
            "elapsed_ms": int((clock - session.started) * 1000),
            "seconds_left": round(max(0.0, limits.seconds - (clock - session.started)), 1),
            "required": list(UNIFORM_CLASSES),
            "labels": dict(CLASS_LABELS),
            "statuses": statuses,
            "confidence": {name: round(item.confidence, 3) for name, item in session.items.items()},
            "seen": [name for name in UNIFORM_CLASSES if statuses[name] == PRESENT],
            "wrong_colour": [name for name in UNIFORM_CLASSES if statuses[name] == WRONG_COLOUR],
            "pending": [name for name in UNIFORM_CLASSES if statuses[name] == NOT_DETECTED],
            "colour_issues": session.violations,
            "colour_notes": {name: item.note for name, item in session.items.items()
                             if item.judged and item.note},
            "not_worn": session.not_worn,
            "coverage": session.coverage,
            "boxes": self._boxes(session, clock),
            "hint": self._hint(session, phase),
            "reason": self._reason(session, phase),
            "attendance": session.attendance,
            "overall_status": (verdict.overall_status if verdict
                               else _OVERALL.get(phase, "partial")),
            "saved": False,
            "mail": None,
        }

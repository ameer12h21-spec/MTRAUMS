"""Uniform / attire detection with bounding boxes.

Wraps the fine-tuned YOLO model in models/uniform/uniform_best.pt. Every
required item is reported as `present` (with a box and a confidence),
`not_detected`, or `wrong_colour` when the detector found the item but the fabric
is not the colour the college's uniform actually is.

The detector only knows object categories, so the colour verdict is a separate
HSV reading of the pixels inside each box. The accepted colours were measured
from the labelled training set with scripts/measure_uniform_palette.py rather
than assumed - that script also reports what share of each class a rule accepts.
The frame is additionally classified by how much of the body is in shot, so the
kiosk can tell "item missing" apart from "camera framed too tightly".

Detecting a garment is not the same as a student wearing it. The detector sees
the whole room, so every box is also hung off the face the pipeline found: the
shirt has to start at that neck, the tie and badges have to lie on that shirt and
the trousers and shoes below it. A uniform on a hanger or a tie held up in a hand
is reported as seen but not worn and cannot complete the checklist.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from . import config

log = logging.getLogger("attendance.uniform")

# torch's own DLLs sit on top of the Microsoft Visual C++ runtime, which a plain Windows
# install does not always have. Saying so is the difference between a fix and a mystery.
VC_RUNTIME_HINT = (
    "Windows is missing the Microsoft Visual C++ 2015-2022 runtime that the uniform model "
    "needs. Install https://aka.ms/vs/17/release/vc_redist.x64.exe, or copy vcruntime140.dll, "
    "vcruntime140_1.dll and msvcp140.dll into the python folder of this build, then restart it."
)

UNIFORM_CLASSES = (
    "uniform_shirt",
    "uniform_pants",
    "black_shoes",
    "tie",
    "college_logo_badge",
    "department_year_badge",
)

CLASS_LABELS = {
    "uniform_shirt": "Uniform shirt",
    "uniform_pants": "Uniform trousers",
    "black_shoes": "Black shoes",
    "tie": "Tie",
    "college_logo_badge": "College logo badge",
    "department_year_badge": "Department / year badge",
}

# BGR colours used for both the server-side evidence image and the JSON payload.
CLASS_COLORS = {
    "uniform_shirt": (52, 163, 255),
    "uniform_pants": (255, 160, 60),
    "black_shoes": (190, 90, 230),
    "tie": (60, 60, 220),
    "college_logo_badge": (61, 220, 132),
    "department_year_badge": (240, 220, 80),
}

# Drawn over a box whose item is present in the wrong colour.
WRONG_COLOUR_COLOR = (60, 190, 255)  # amber, BGR
# Drawn over a garment that is in the room but not on the student.
DETACHED_COLOR = (150, 150, 150)  # grey, BGR

# Items the camera can reasonably see when only the upper body is framed.
UPPER_BODY_CLASSES = ("uniform_shirt", "tie", "college_logo_badge", "department_year_badge")
LOWER_BODY_CLASSES = ("uniform_pants", "black_shoes")

# An item's verdict only moves upwards: a colour violation outranks compliance, which
# outranks "not seen yet". Used both when a session folds frames together and when a
# day record is merged, so the two agree about what beats what.
STATUS_RANK = {"not_detected": 0, "present": 1, "wrong_colour": 2}

# Which framings see how much of the body, widest last. A record keeps the widest it
# was ever shown, so a close-up frame cannot shrink the items a student is judged on.
COVERAGE_RANK = {"unknown": 0, "upper_body": 1, "three_quarter": 2, "full_body": 3}

# --- worn, or merely in the room ---------------------------------------------
# The detector reports every garment in shot: the shirt on the hanger by the
# door, the tie borrowed from a classmate and held up for the camera. Only what
# the person in front of the lens is actually wearing may satisfy the checklist,
# so every detection is hung off the face that was just found - the shirt has to
# start where that neck is and reach below that chin, the tie and the badges have
# to lie on that shirt, the trousers under it and the shoes under them. Anything
# else is kept as `detached`: seen, but not worn.
FACE_PAD = 0.55          # face widths of shoulder allowed on either side of the head
CHIN_SLACK = 0.30        # face heights a shirt may stop short of the chin
SHIRT_DROP = 1.10        # face lengths the shirt top may sit below the chin
SEAM_SLACK = 0.35        # parent heights a lower garment may overlap upwards
MIN_CONTAINMENT = 0.55   # share of a tie or badge that must lie inside the shirt
SHIRT_GROW = 0.12        # how much the shirt box is widened before that test

# OpenCV stores hue as 0-179. Below these readings a pixel is grey/white/black
# rather than a colour, no matter what the hue channel says.
SATURATION_FLOOR = 45
VALUE_FLOOR = 45
ACHROMATIC_SHARE = 0.15
# Below this brightness a chromatic fabric is named "dark <colour>".
DARK_READING = 110

# Band boundaries are chosen so that every hue the colour rules below accept is
# named after the colour the uniform is supposed to be. An azure badge lands at
# hue 96, a golden badge at hue 22 and a crimson tie at hue 168: all three are
# reported as blue, yellow and red, because that is what the student is wearing
# and arguing with the caption about the cyan end of blue wastes everyone's time.
HUE_BANDS = (
    (10, "red"),
    (18, "orange"),
    (35, "yellow"),
    (50, "yellow-green"),
    (85, "green"),
    (130, "blue"),
    (139, "purple"),
    (180, "red"),
)


@dataclass(frozen=True)
class ColourRule:
    """What a compliant example of one class looks like in HSV terms.

    `hues` are accepted OpenCV hue ranges (the axis is 0-179). `max_value` caps
    brightness for the items that are defined by being dark, and
    `max_shirt_ratio` is the same test made relative to the shirt in the frame, so
    a dim room or bright sunlight cannot turn black trousers into a violation.
    """

    expected: str
    hues: tuple[tuple[int, int], ...] = ()
    min_saturation: int = SATURATION_FLOOR
    max_value: int | None = None
    max_shirt_ratio: float | None = None
    # A tie box is mostly the shirt behind it, so sample its centre column.
    centre_strip: bool = False


# Measured against datasets/uniform: 782 labelled boxes, checked by
# scripts/check_uniform_rules.py, which fails if a rule drifts below the data.
COLOUR_RULES: dict[str, ColourRule] = {
    # 99% of labelled shirts are a saturated blue at hue 106-114.
    "uniform_shirt": ColourRule(expected="blue", hues=((90, 130),), min_saturation=55),
    # Trousers read black, dark grey or dark navy: every labelled box sits at
    # value <= 171 and below 0.90 of its own shirt.
    "uniform_pants": ColourRule(expected="black", max_value=175, max_shirt_ratio=0.80),
    # Shoes are the noisiest box (small, at the frame edge, against a bright floor).
    "black_shoes": ColourRule(expected="black", max_value=200, max_shirt_ratio=0.95),
    # Crimson ties sit at hue 140-179 and 0-10 either side of the red seam; sampling
    # the centre column stops the shirt behind from being read as the tie.
    "tie": ColourRule(expected="red", hues=((140, 179), (0, 10)), min_saturation=90,
                      centre_strip=True),
    # The badge is a lighter, sometimes azure blue, so its band starts 4 degrees lower
    # than the shirt's; both ends stay inside the range colour_name() calls blue.
    "college_logo_badge": ColourRule(expected="blue", hues=((86, 130),), min_saturation=45),
    # 95% of year badges are a golden yellow at hue 19-30.
    "department_year_badge": ColourRule(expected="yellow", hues=((18, 35),), min_saturation=100),
}


@dataclass
class ColourReading:
    """What the pixels inside one box actually look like."""

    colour: str
    hue: float
    saturation: float
    value: float
    pixels: int

    def as_dict(self) -> dict:
        return {"colour": self.colour, "hue": round(self.hue, 1),
                "saturation": round(self.saturation, 1), "value": round(self.value, 1),
                "pixels": self.pixels}


def hue_bands() -> list[tuple[float, float, str]]:
    """(lower, upper, name) over the 0-179 hue axis; red wraps, so it appears twice."""
    bands, lower = [], 0.0
    for upper, name in HUE_BANDS:
        bands.append((lower, upper, name))
        lower = upper
    return bands


def colour_name(hue: float, saturation: float, value: float) -> str:
    """A plain-English colour for one HSV reading; hue -1 means 'no colour'."""
    if hue < 0:
        return "black" if value < 80 else ("white" if value > 170 else "grey")
    if value < VALUE_FLOOR:
        return "black" if saturation < SATURATION_FLOOR else "dark"
    if saturation < SATURATION_FLOOR:
        return "white" if value > 170 else "grey"
    for lower, upper, name in hue_bands():
        if lower <= hue <= upper:
            # Navy trousers read as a shade of blue, not as black, and an operator
            # needs to see that.
            return f"dark {name}" if value < DARK_READING else name
    return "red"


def _crop(image: np.ndarray, box: tuple[int, int, int, int], strip: bool) -> np.ndarray | None:
    """The interior of a detection box, pulled away from the edges and the background."""
    height, width = image.shape[:2]
    x1, y1 = int(max(0, min(width - 2, box[0]))), int(max(0, min(height - 2, box[1])))
    x2, y2 = int(max(x1 + 2, min(width, box[2]))), int(max(y1 + 2, min(height, box[3])))
    if x2 - x1 < 6 or y2 - y1 < 6:
        return None
    box_w, box_h = x2 - x1, y2 - y1
    if strip:
        # Narrow items are usually labelled with a box wider than the item itself.
        inset_x, inset_y = int(box_w * 0.30), int(box_h * 0.15)
    else:
        inset_x = inset_y = max(2, int(min(box_w, box_h) * 0.20))
    crop = image[y1 + inset_y:y2 - inset_y, x1 + inset_x:x2 - inset_x]
    return crop if crop.size else None


def read_colour(image: np.ndarray, box: tuple[int, int, int, int], strip: bool = False) -> ColourReading | None:
    """Median hue / saturation / value of the chromatic pixels inside one box.

    The hue is the median *inside the busiest hue band*, not over the whole box:
    red wraps around the 0/179 seam, and the arithmetic mean of a wrapped channel
    lands on the garment's complement, which is how a crimson tie can be reported
    as blue.
    """
    crop = _crop(image, box, strip)
    if crop is None:
        return None
    if max(crop.shape[:2]) > 260:  # colour is a low-frequency signal; subsample it
        scale = max(2, int(max(crop.shape[:2]) / 130))
        crop = crop[::scale, ::scale]
    pixels = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    value = float(np.median(pixels[:, 2]))
    saturation = float(np.median(pixels[:, 1]))
    chroma = pixels[(pixels[:, 1] >= SATURATION_FLOOR) & (pixels[:, 2] >= VALUE_FLOOR)]
    if len(chroma) < max(20, ACHROMATIC_SHARE * len(pixels)):
        return ColourReading(colour_name(-1.0, saturation, value), -1.0, saturation, value, len(pixels))
    best, best_count = None, 0
    for lower, upper, _name in hue_bands():
        inside = chroma[(chroma[:, 0] >= lower) & (chroma[:, 0] <= upper)]
        if len(inside) > best_count:
            best, best_count = inside, len(inside)
    if best is None:
        return ColourReading(colour_name(-1.0, saturation, value), -1.0, saturation, value, len(pixels))
    hue = float(np.median(best[:, 0]))
    return ColourReading(colour_name(hue, saturation, value), hue, saturation, value, len(pixels))


def check_colour(rule: ColourRule, reading: ColourReading,
                 shirt_value: float | None = None) -> bool:
    """True when a detected item is the colour the uniform is supposed to be."""
    if rule.hues and (reading.hue < 0 or reading.saturation < rule.min_saturation
                      or not any(lower <= reading.hue <= upper for lower, upper in rule.hues)):
        return False
    if rule.max_value is not None or rule.max_shirt_ratio is not None:
        if rule.max_value is not None and reading.value <= rule.max_value:
            return True
        # Relative darkness survives a change of exposure or a white wall.
        return bool(rule.max_shirt_ratio is not None and shirt_value
                    and reading.value <= rule.max_shirt_ratio * shirt_value)
    return True


@dataclass
class Detection:
    name: str
    box: tuple[int, int, int, int]
    score: float
    colour: ColourReading | None = None
    colour_ok: bool | None = None
    worn: bool = True

    @property
    def label(self) -> str:
        return CLASS_LABELS.get(self.name, self.name)

    @property
    def colour_note(self) -> str:
        """A one-line explanation of a colour violation, empty when it is compliant."""
        rule = COLOUR_RULES.get(self.name)
        if rule is None or self.colour is None or self.colour_ok is not False:
            return ""
        return f"{self.label} is {self.colour.colour}, expected {rule.expected}"

    def as_dict(self, width: int, height: int) -> dict:
        x1, y1, x2, y2 = self.box
        color = CLASS_COLORS.get(self.name, (255, 255, 255))
        if self.colour_ok is False:
            color = WRONG_COLOUR_COLOR
        if not self.worn:
            color = DETACHED_COLOR
        # A result built without a decoded frame still has to serialise.
        width, height = max(width, 1), max(height, 1)
        payload = {
            "class": self.name,
            "label": self.label,
            "score": round(self.score, 3),
            "box": [x1, y1, x2, y2],
            "normalized": [x1 / width, y1 / height, x2 / width, y2 / height],
            "worn": self.worn,
            "color": [color[2], color[1], color[0]],  # rgb for the browser
        }
        if self.colour is not None:
            payload["colour"] = self.colour.as_dict()
            payload["colour_ok"] = self.colour_ok
            payload["expected_colour"] = COLOUR_RULES[self.name].expected
            if self.colour_note:
                payload["note"] = self.colour_note
        if not self.worn:
            payload["note"] = "in the room, not worn"
        return payload


def overall_status_of(statuses: dict[str, str], coverage: str, model_version: str) -> str:
    """The verdict for a set of item statuses, whatever produced them.

    Shared by one camera frame and by a merged day record, so both use the same
    vocabulary and the same ranking of findings.
    """
    if model_version == "unavailable":
        return "model_unavailable"
    # A wrong-colour item outranks an incomplete framing: it means somebody is
    # wearing non-regulation clothing, which is the more actionable finding.
    if any(value == "wrong_colour" for value in statuses.values()):
        return "colour_violation"
    judgeable = UPPER_BODY_CLASSES if coverage == "upper_body" else UNIFORM_CLASSES
    found = [name for name in judgeable if statuses.get(name, "not_detected") != "not_detected"]
    if not found:
        return "not_detected"
    if len(found) < len(judgeable):
        return "partial"
    return "complete"


def reason_of(missing: list[str], colour_issues: list[str], not_worn: list[str] | None = None,
              partial_framing: bool = False) -> str:
    """Why a uniform is not compliant, in one sentence for the operator."""
    parts = []
    if missing:
        parts.append("not detected: " + ", ".join(missing))
    if not_worn:
        parts.append("in the room but not worn: " + ", ".join(not_worn))
    if colour_issues:
        parts.append("; ".join(colour_issues))
    if partial_framing:
        parts.append("the camera only saw the upper body")
    return "; ".join(parts)


@dataclass
class UniformResult:
    statuses: dict[str, str] = field(default_factory=dict)
    confidence: dict[str, float] = field(default_factory=dict)
    detections: list[Detection] = field(default_factory=list)
    colour_issues: list[str] = field(default_factory=list)
    failure_reason: str = ""
    model_version: str = "unavailable"
    coverage: str = "unknown"
    image_size: tuple[int, int] = (0, 0)
    evidence_path: str | None = None
    detached: list[Detection] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.statuses:
            self.statuses = {name: "not_detected" for name in UNIFORM_CLASSES}
        if not self.confidence:
            self.confidence = {}
        if not self.colour_issues:
            self.colour_issues = [note for detection in self.detections if (note := detection.colour_note)]

    def _judgeable(self) -> list[str]:
        """The items this framing can actually be graded on."""
        if self.coverage == "upper_body":
            # Lower-body items cannot be judged from this framing.
            return list(UPPER_BODY_CLASSES)
        return list(UNIFORM_CLASSES)

    @property
    def overall_status(self) -> str:
        return overall_status_of(self.statuses, self.coverage, self.model_version)

    @property
    def missing_items(self) -> list[str]:
        not_worn = {detection.name for detection in self.detached}
        return [CLASS_LABELS[name] for name in self._judgeable()
                if self.statuses[name] == "not_detected" and name not in not_worn]

    @property
    def not_worn(self) -> list[str]:
        """Garments the detector found in the room but not on the student."""
        return sorted({CLASS_LABELS.get(d.name, d.name) for d in self.detached})

    @property
    def reason(self) -> str:
        """Why the frame is not compliant, in one sentence for the operator."""
        return reason_of(self.missing_items, self.colour_issues, self.not_worn)

    def as_record(self) -> dict:
        return {
            **{f"{name}_status": self.statuses[name] for name in UNIFORM_CLASSES},
            "overall_status": self.overall_status,
            "failure_reason": self.failure_reason or self.reason,
            "confidence_json": json.dumps(self.confidence, sort_keys=True),
            "colour_json": json.dumps(self.colours(), sort_keys=True),
            "evidence_image_path": self.evidence_path,
            "model_version": self.model_version,
            "coverage": self.coverage,
        }

    def colours(self) -> dict[str, dict]:
        """What fabric colour was read inside each box, kept so a stored row can
        still explain itself days later in an e-mail or CSV."""
        readings: dict[str, dict] = {}
        for detection in self.detections:
            rule = COLOUR_RULES.get(detection.name)
            if rule is None or detection.colour is None or detection.name in readings:
                continue
            readings[detection.name] = {"colour": detection.colour.colour,
                                        "expected": rule.expected,
                                        "ok": bool(detection.colour_ok)}
        return readings

    def as_payload(self) -> dict:
        width, height = self.image_size
        return {
            "available": self.model_version != "unavailable",
            "overall_status": self.overall_status,
            "coverage": self.coverage,
            "failure_reason": self.failure_reason,
            "reason": self.reason,
            "model_version": self.model_version,
            "missing": self.missing_items,
            "required": self._judgeable(),  # what this framing can actually be graded on
            "not_worn": self.not_worn,
            "colour_issues": self.colour_issues,
            "statuses": self.statuses,
            "confidence": self.confidence,
            "items": [detection.as_dict(width, height) for detection in self.detections],
            "unworn": [detection.as_dict(width, height) for detection in self.detached],
        }


def _decode(image_bytes: bytes) -> np.ndarray:
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image could not be decoded.")
    return image


def _box_width(box: tuple[int, int, int, int]) -> int:
    return max(0, box[2] - box[0])


def _box_height(box: tuple[int, int, int, int]) -> int:
    return max(0, box[3] - box[1])


def _grow(box: tuple[int, int, int, int], fraction: float) -> tuple[int, int, int, int]:
    dx, dy = _box_width(box) * fraction, _box_height(box) * fraction
    return (int(box[0] - dx), int(box[1] - dy), int(box[2] + dx), int(box[3] + dy))


def _inside(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> bool:
    """Is most of `inner` inside `outer`? Boxes are sloppy, so 'most' not 'all'."""
    overlap_x = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    overlap_y = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = max(1, _box_width(inner) * _box_height(inner))
    return overlap_x * overlap_y >= MIN_CONTAINMENT * area


@dataclass(frozen=True)
class Wearer:
    """The person whose clothing is being graded, described by their face box.

    `face` is None on the upload page before the face engine has answered, and
    then only the relationships between the garments themselves can be checked;
    a bare frame is not enough to tell a worn shirt from a spare one.
    """

    face: tuple[int, int, int, int] | None
    width: int
    height: int

    @property
    def column(self) -> tuple[float, float]:
        """The band of pixels a worn garment's centre has to fall inside."""
        if self.face is None:
            return 0.0, float(self.width)
        pad = _box_width(self.face) * FACE_PAD
        return max(0.0, self.face[0] - pad), min(float(self.width), self.face[2] + pad)

    def wears_column(self, box: tuple[int, int, int, int]) -> bool:
        left, right = self.column
        return left <= (box[0] + box[2]) / 2 <= right

    def hangs_from_neck(self, box: tuple[int, int, int, int]) -> bool:
        """A shirt starts at this person's shoulders and covers their chin line."""
        if self.face is None:
            return True
        chin, face_h = self.face[3], max(1, _box_height(self.face))
        return box[3] >= chin - CHIN_SLACK * face_h and box[1] <= chin + SHIRT_DROP * face_h

    def under_chin(self, box: tuple[int, int, int, int]) -> bool:
        """Nothing anybody is wearing starts above the line of their chin."""
        if self.face is None:
            return True
        return box[1] >= self.face[3] - CHIN_SLACK * max(1, _box_height(self.face))

    def hangs_below(self, box: tuple[int, int, int, int], parent: tuple[int, int, int, int]) -> bool:
        """Trousers start where the shirt ends, and shoes where the trousers do.

        A long shirt box can swallow the top of the trousers it is worn over, so
        the alternative is that the lower garment hangs out past its hem: both
        cannot be true of clothing held up in front of the chest.
        """
        return box[1] >= parent[3] - SEAM_SLACK * max(1, _box_height(parent)) or box[3] >= parent[3]


def _overlaps_x(box: tuple[int, int, int, int], parent: tuple[int, int, int, int],
                fraction: float = 0.25) -> bool:
    """Do these two garments share the same column of body? Legs hang under a torso."""
    overlap = min(box[2], parent[2]) - max(box[0], parent[0])
    narrow = max(1, min(_box_width(box), _box_width(parent)))
    return overlap >= fraction * narrow


def _choose(items: list[Detection], ok) -> Detection | None:
    """The best-scoring box that could be the one this person is wearing."""
    fits = [item for item in items if ok(item.box)]
    return max(fits, key=lambda item: item.score) if fits else None


def associate_worn(
    candidates: dict[str, list[Detection]],
    width: int,
    height: int,
    face_box: tuple[int, int, int, int] | None = None,
) -> tuple[dict[str, Detection], list[Detection]]:
    """Split what the detector saw into what the student wears and what it did not."""
    wearer = Wearer(face_box, width, height)
    worn: dict[str, Detection] = {}

    # The shirt is the anchor: it has to start at this neck and cover this chin,
    # and of the shirts that could, the biggest is the torso and not a spare.
    shirts = [item for item in candidates.get("uniform_shirt", [])
              if wearer.wears_column(item.box) and wearer.hangs_from_neck(item.box)]
    shirt = max(shirts, key=lambda item: _box_width(item.box) * _box_height(item.box)) if shirts else None
    if shirt is not None:
        worn["uniform_shirt"] = shirt
    torso = shirt.box if shirt else None

    # A tie or badge worn by this student lies on their own shirt, so the shirt
    # box - not the head - is what decides. Turning sideways must not cost marks.
    for name in ("tie", "college_logo_badge", "department_year_badge"):
        item = _choose(candidates.get(name, []), lambda box: _on_shirt(box, torso, wearer))
        if item is not None:
            worn[name] = item

    # A garment one level down is judged against the one above it, so borrowed
    # shoes held up beside the head cannot fill the shoes box on the checklist.
    pants = _choose(candidates.get("uniform_pants", []), lambda box: _under(box, torso, wearer))
    if pants is not None:
        worn["uniform_pants"] = pants
    legs = pants.box if pants else torso
    shoes = _choose(candidates.get("black_shoes", []), lambda box: _under(box, legs, wearer))
    if shoes is not None:
        worn["black_shoes"] = shoes

    # A second shoe is the other foot, not a spare pair, so a class that is
    # already satisfied reports only the box it accepted. A class nobody is
    # wearing reports every box it found: that is the tie in the hand.
    detached = [item for name, group in candidates.items() if name not in worn for item in group]
    for item in detached:
        item.worn = False
    return worn, detached


def _on_shirt(box, torso, wearer: Wearer) -> bool:
    """Is this tie or badge on the student's own shirt, or only near it?"""
    if torso is not None:
        return _inside(box, _grow(torso, SHIRT_GROW))
    # With no shirt to anchor it, the chin line inside their own column is all we have.
    return wearer.wears_column(box) and wearer.under_chin(box)


def _under(box, parent, wearer: Wearer) -> bool:
    """Does this garment hang under the one above it, in the same column of body?"""
    if parent is not None:
        return wearer.under_chin(box) and wearer.hangs_below(box, parent) and _overlaps_x(box, parent)
    return wearer.wears_column(box) and wearer.under_chin(box)


def _clean_face(face_box) -> tuple[int, int, int, int] | None:
    """Accept the four numbers a face detector reports, ignore anything else."""
    try:
        x1, y1, x2, y2 = (int(value) for value in face_box)
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


class UniformDetector:
    def __init__(self, model_path: Path = config.UNIFORM_MODEL):
        self.model_path = Path(model_path)
        self._model = None
        self._error = ""
        self._names: dict[int, str] = {}
        self._lock = threading.Lock()
        # True once the environment itself has refused to load the engine: retrying a
        # broken torch import on every frame would only slow the kiosk down.
        self._fatal = False

    def load(self) -> None:
        if self._model is not None or self._error == "loading" or self._fatal:
            return
        try:
            from ultralytics import YOLO  # heavy import, kept lazy
        except ImportError:
            self._error = "ultralytics is not installed in this environment."
            self._fatal = True
            return
        except OSError as exc:
            # torch's DLLs need the Microsoft Visual C++ runtime, and a laptop without it
            # fails here rather than at the weight file.
            self._error = f"{VC_RUNTIME_HINT} ({exc})"
            self._fatal = True
            return
        if not self.model_path.is_file():
            self._error = f"Uniform model not found at {self.model_path}."
            return
        self._error = "loading"
        try:
            model = YOLO(str(self.model_path))
            model.fuse()
            names = {int(index): str(name) for index, name in model.names.items()}
            recognised = {name for name in names.values()}
            missing = [item for item in UNIFORM_CLASSES if item not in recognised]
            if missing:
                self._error = (f"Model {self.model_path.name} is missing required classes {missing}; "
                               f"it only has {sorted(recognised)}.")
                return
            self._model = model
            self._names = names
            self._error = ""
        except Exception as exc:
            self._model = None
            self._error = f"Uniform model failed to load: {exc}"

    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def error(self) -> str:
        return "" if self._model is not None else self._error

    @property
    def model_version(self) -> str:
        return self.model_path.name if self.available else "unavailable"

    def warmup(self) -> None:
        self.load()
        if not self.available:
            return
        try:
            self._model.predict(source=np.zeros((320, 320, 3), dtype=np.uint8), verbose=False)
        except Exception as exc:
            # The dummy pass pulls in torchvision; a broken torch/torchvision pair
            # must not take down start-up or the repair endpoint, because real
            # frames go through detect(), which reports its own errors.
            log.warning("Uniform warm-up skipped: %s", exc)

    def detect(self, image_bytes: bytes,
               face_box: tuple[int, int, int, int] | None = None) -> UniformResult:
        """Grade one frame, hanging every garment off `face_box` when there is one.

        The pipeline passes the box of the face it just matched, so a tie held up
        in a hand or a spare uniform on a hanger behind the student is reported as
        seen-but-not-worn instead of ticking a box on the checklist.
        """
        self.load()
        if not self.available:
            return UniformResult(
                failure_reason="model_unavailable",
                model_version="unavailable",
            )
        try:
            image = _decode(image_bytes)
        except Exception as exc:
            return UniformResult(failure_reason=f"decode_error: {exc}", model_version=self.model_version)

        height, width = image.shape[:2]
        with self._lock:  # ultralytics models are not reentrant
            try:
                results = self._model.predict(
                    source=image, imgsz=config.UNIFORM_IMG_SIZE,
                    conf=config.UNIFORM_CONF, line_width=2, verbose=False,
                )
            except Exception as exc:
                return UniformResult(failure_reason=f"inference_error: {exc}", model_version=self.model_version)

        candidates: dict[str, list[Detection]] = {}
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                name = self._names.get(int(box.cls[0]))
                if name not in UNIFORM_CLASSES:
                    continue
                x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
                candidates.setdefault(name, []).append(Detection(name, (x1, y1, x2, y2), float(box.conf[0])))

        worn, detached = associate_worn(candidates, width, height, _clean_face(face_box))

        if config.UNIFORM_COLOUR_CHECK:
            _apply_colour(image, worn)

        statuses = {name: _status(name, worn) for name in UNIFORM_CLASSES}
        confidence = {name: round(detection.score, 3) for name, detection in worn.items()}
        return UniformResult(
            statuses=statuses,
            confidence=confidence,
            detections=sorted(worn.values(), key=lambda item: -item.score),
            model_version=self.model_version,
            coverage=_coverage(worn, height),
            image_size=(width, height),
            detached=sorted(detached, key=lambda item: -item.score),
        )

    def annotate(self, image: np.ndarray, result: UniformResult) -> np.ndarray:
        """Draw uniform boxes onto a copy of the frame (server-side evidence)."""
        canvas = image.copy()
        for detection in [*result.detections, *result.detached]:
            color = CLASS_COLORS.get(detection.name, (255, 255, 255))
            if detection.colour_ok is False:
                color = WRONG_COLOUR_COLOR
            if not detection.worn:
                color = DETACHED_COLOR
            x1, y1, x2, y2 = detection.box
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            caption = detection.colour_note or f"{detection.label} {detection.score:.2f}"
            if not detection.worn:
                caption = f"{detection.label} NOT WORN"
            _text(canvas, caption, (x1, max(16, y1 - 6)), color)
        return canvas


def _status(name: str, best: dict[str, Detection]) -> str:
    """present / wrong_colour / not_detected for one required item."""
    detection = best.get(name)
    if detection is None:
        return "not_detected"
    return "wrong_colour" if detection.colour_ok is False else "present"


def _plain_dark(rule: ColourRule, reading: ColourReading, accepted: bool) -> ColourReading:
    """Report an accepted dark item as black, which is all a dress code asks for.

    Navy trousers and black trousers are the same garment to a uniform rule and hard
    to tell apart in a dim classroom, so the shade name is dropped once the rule has
    taken them: an operator who reads "blue trousers" on a box the system has just
    accepted concludes that the model is broken. An item the rule turned down keeps
    its real colour, because that is the finding worth showing.
    """
    if rule.expected == "black" and accepted and reading.colour != "black":
        return replace(reading, colour="black")
    return reading


def _apply_colour(image: np.ndarray, best: dict[str, Detection]) -> None:
    """Read the fabric colour of every detection and grade it against the rule.

    The shirt is measured first because the dark-clothing rules are relative to
    it: a black trouser looks different under a warm lamp, but it is always
    darker than the blue shirt above it.
    """
    readings = {name: read_colour(image, detection.box,
                                  COLOUR_RULES[name].centre_strip if name in COLOUR_RULES else False)
                for name, detection in best.items()}
    baseline = readings.get("uniform_shirt")
    shirt_value = baseline.value if baseline is not None else None
    for name, detection in best.items():
        rule = COLOUR_RULES.get(name)
        reading = readings[name]
        if rule is None or reading is None:
            continue
        accepted = check_colour(rule, reading, shirt_value)
        detection.colour = _plain_dark(rule, reading, accepted)
        detection.colour_ok = accepted


def _text(image: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    x, y = origin
    cv2.rectangle(image, (x, y - th - 4), (x + tw + 4, y + baseline), (0, 0, 0), -1)
    cv2.putText(image, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def _coverage(detections: dict[str, Detection], height: int) -> str:
    """Estimate how much of the body the frame contains."""
    if "black_shoes" in detections:
        return "full_body"
    if "uniform_pants" in detections:
        return "three_quarter"
    lowest = max((detection.box[3] for detection in detections.values()), default=0)
    if lowest >= height * 0.85:
        return "three_quarter"
    return "upper_body"

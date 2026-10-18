"""Face detection and recognition engine.

YuNet (OpenCV) detects faces and their five landmarks; each face is affine-warped
to the canonical 112x112 ArcFace template and embedded by the w600k_mbf ONNX
model into a 512-d unit vector. Matching is cosine similarity, so a higher score
means a better match (this is the opposite of the old dlib distance convention).
"""

from __future__ import annotations

import threading
import time
import time

import cv2
import numpy as np

from . import config

# Canonical 112x112 ArcFace landmark template (InsightFace alignment).
ARCFACE_TEMPLATE = np.array(
    [
        [38.293, 46.645],
        [73.532, 46.645],
        [56.032, 71.209],
        [41.505, 91.368],
        [71.330, 91.368],
    ],
    dtype=np.float32,
)

# YuNet returns landmarks as (eye_a, eye_b, nose, mouth_a, mouth_b) in the order
# the model emits them. This permutation maps that order onto the ArcFace
# template above; scripts/verify_face_engine.py measured it as the most
# consistent of the plausible orderings.
YUNET_TO_TEMPLATE = (0, 1, 2, 3, 4)

FACE_COLOR = (61, 220, 132)
UNKNOWN_COLOR = (52, 163, 255)


class FaceEngineUnavailable(RuntimeError):
    """Raised when the ONNX models or their runtime are not usable."""


def _decode(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError("Empty image payload.")
    if len(image_bytes) > 12 * 1024 * 1024:
        raise ValueError("Image is too large.")
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image could not be decoded.")
    return image


def _resized(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image, 1.0
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


class Face:
    __slots__ = ("box", "score", "embedding", "quality", "origin")

    def __init__(self, box: tuple[int, int, int, int], score: float,
                 embedding: np.ndarray | None = None, quality: float = 0.0,
                 origin: str = "close"):
        self.box = box
        self.score = score
        self.embedding = embedding
        self.quality = quality
        # "close" came from the ordinary pass; "hunt" had to be cropped and
        # enlarged out of a small box, so its embedding deserves less trust.
        self.origin = origin

    def normalized(self, width: int, height: int) -> list[float]:
        x1, y1, x2, y2 = self.box
        return [x1 / width, y1 / height, x2 / width, y2 / height]

    def as_dict(self) -> dict:
        return {"box": list(self.box), "score": round(float(self.score), 3),
                "quality": round(float(self.quality), 2), "origin": self.origin}


class FaceEngine:
    def __init__(self) -> None:
        self._detector = None
        self._hunt = None
        self._session = None
        self._error = ""
        self._input_name = ""
        self._lock = threading.Lock()
        self._last_hunt = 0.0
        self._last_hunt_found = False

    # ---------------------------------------------------------------- loading
    def load(self) -> None:
        if self._detector is not None and self._session is not None:
            return
        if not config.YUNET_MODEL.is_file() or not config.ARCFACE_MODEL.is_file():
            self._error = "Face model files are missing. Run scripts/download_models.py."
            return
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.log_severity_level = 3
            self._session = ort.InferenceSession(
                str(config.ARCFACE_MODEL), sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name
            self._detector = self._new_detector(config.FACE_DETECT_SCORE)
            # A second detector, because OpenCV bakes the score threshold into the
            # object: the hunt wants to see boxes the strict one would ignore.
            self._hunt = self._new_detector(config.FACE_HUNT_SCORE)
            self._error = ""
        except Exception as exc:  # pragma: no cover - depends on local files
            self._session = None
            self._detector = None
            self._hunt = None
            self._error = f"Face engine failed to load: {exc}"

    def _new_detector(self, score: float):
        return cv2.FaceDetectorYN.create(
            str(config.YUNET_MODEL), "", (320, 320),
            score, config.FACE_NMS, config.FACE_MAX_FACES,
        )

    @property
    def available(self) -> bool:
        return self._detector is not None and self._session is not None

    @property
    def error(self) -> str:
        return self._error

    def warmup(self) -> None:
        """Prime the ONNX session so the first live frame is not slow."""
        self.load()
        if not self.available:
            return
        blank = np.zeros((config.INFER_SIZE, config.INFER_SIZE, 3), dtype=np.uint8)
        self.detect(blank)
        crop = cv2.resize(blank, (112, 112))
        self._run_recognition(crop)

    # -------------------------------------------------------------- detection
    def detect(self, image: np.ndarray, embed: bool = True,
               min_px: int = config.FACE_MIN_PX, detector=None) -> list[Face]:
        """Return faces with boxes in this image's own pixel coordinates."""
        if not self.available:
            self.load()
        if not self.available:
            raise FaceEngineUnavailable(self._error or "Face engine is not available.")

        detector = self._detector if detector is None else detector
        origin = "close" if detector is self._detector else "hunt"
        height, width = image.shape[:2]
        # YuNet keeps per-detector state, so only one frame may use it at a time.
        with self._lock:
            detector.setInputSize((width, height))
            try:
                _, raw = detector.detect(image)
            except cv2.error as exc:  # pragma: no cover
                raise FaceEngineUnavailable(f"Face detection failed: {exc}") from exc
        if raw is None or len(raw) == 0:
            return []

        faces: list[Face] = []
        for row in raw:
            x, y, w, h = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            landmarks = np.array([[row[4 + i * 2], row[5 + i * 2]] for i in range(5)], dtype=np.float32)
            score = float(row[14])
            x1 = max(0, int(x))
            y1 = max(0, int(y))
            x2 = min(width, int(x + w))
            y2 = min(height, int(y + h))
            if min(x2 - x1, y2 - y1) < min_px:
                continue
            face = Face((x1, y1, x2, y2), score, quality=_quality(image, (x1, y1, x2, y2)),
                        origin=origin)
            if embed:
                crop = align(image, landmarks)
                if crop is not None:
                    face.embedding = self._run_recognition(crop)
            faces.append(face)

        faces.sort(key=lambda item: (item.box[2] - item.box[0]) * (item.box[3] - item.box[1]), reverse=True)
        return faces[: config.FACE_MAX_FACES]

    # ------------------------------------------------------- far-field hunt
    # A face of 30 px is not recognisable, but it is a very good address: it says
    # where to look. Cropping around it, enlarging to a fixed size and lifting the
    # contrast turns the same pixels into something ArcFace can align and embed,
    # which is the difference between "no face detected" and a named student.

    def _enhance(self, crop: np.ndarray) -> np.ndarray:
        """Flat-lit and slightly soft are the two things a laptop webcam far away gives."""
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        equalised = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        blurred = cv2.GaussianBlur(equalised, (0, 0), 3)
        sharpened = cv2.addWeighted(equalised, 1.5, blurred, -0.5, 0)
        return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)

    def _square(self, image: np.ndarray, box: tuple[int, int, int, int], side: int) -> tuple[int, int, np.ndarray]:
        height, width = image.shape[:2]
        side = max(32, min(side, height, width))
        centre_x, centre_y = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        x1 = int(np.clip(centre_x - side // 2, 0, width - side))
        y1 = int(np.clip(centre_y - side // 2, 0, height - side))
        return x1, y1, image[y1:y1 + side, x1:x1 + side]

    def _zoom_face(self, image: np.ndarray, box: tuple[int, int, int, int]) -> Face | None:
        """Enlarge the neighbourhood of one small box and look again inside it."""
        side = int(max(box[2] - box[0], box[3] - box[1]) * config.FACE_HUNT_CROP)
        x1, y1, crop = self._square(image, box, side)
        if crop.size == 0:
            return None
        target = config.FACE_HUNT_TARGET
        zoom = target / max(crop.shape[:2])
        enlarged = self._enhance(cv2.resize(crop, (target, target), interpolation=cv2.INTER_CUBIC))
        for face in self.detect(enlarged, embed=True, min_px=config.FACE_HUNT_MIN_PX,
                                detector=self._hunt):
            inverse = 1.0 / zoom
            moved = (int(face.box[0] * inverse) + x1, int(face.box[1] * inverse) + y1,
                     int(face.box[2] * inverse) + x1, int(face.box[3] * inverse) + y1)
            # Quality and the embedding come from different pictures: the box goes
            # back onto the real pixels, where blur is blur and cannot be sharpened
            # away, and the embedding keeps the enlarged crop it was computed from.
            return Face(moved, face.score, face.embedding,
                        quality=_quality(image, moved), origin="hunt")
        return None

    def _tile_faces(self, image: np.ndarray) -> list[Face]:
        """No seed box at all: sweep the frame in overlapping quarters."""
        count = max(1, config.FACE_HUNT_TILES)
        height, width = image.shape[:2]
        overlap = 0.25
        tile_w = min(width, int(width * (0.5 + overlap / 2)))
        tile_h = min(height, int(height * (0.5 + overlap / 2)))
        faces: list[Face] = []
        for row in range(count):
            for column in range(count):
                y1 = 0 if count == 1 else row * (height - tile_h) // (count - 1)
                x1 = 0 if count == 1 else column * (width - tile_w) // (count - 1)
                tile = image[y1:y1 + tile_h, x1:x1 + tile_w]
                if tile.size == 0:
                    continue
                zoom = max(config.FACE_HUNT_TARGET / max(tile.shape[:2]), 1.6)
                enlarged = self._enhance(cv2.resize(tile, None, fx=zoom, fy=zoom,
                                                    interpolation=cv2.INTER_CUBIC))
                for face in self.detect(enlarged, embed=True, min_px=config.FACE_HUNT_MIN_PX,
                                        detector=self._hunt):
                    inverse = 1.0 / zoom
                    moved = (int(face.box[0] * inverse) + x1, int(face.box[1] * inverse) + y1,
                             int(face.box[2] * inverse) + x1, int(face.box[3] * inverse) + y1)
                    faces.append(Face(moved, face.score, face.embedding,
                                      quality=_quality(image, moved), origin="hunt"))
        return _merge(faces)

    def hunt(self, image: np.ndarray) -> list[Face]:
        """Second look at a frame the fast pass found nobody in."""
        seeds = self.detect(image, embed=False, min_px=config.FACE_HUNT_MIN_PX,
                            detector=self._hunt)
        found: list[Face] = []
        for seed in seeds[: config.FACE_MAX_FACES]:
            face = self._zoom_face(image, seed.box)
            if face is not None:
                found.append(face)
        if not found:
            found = self._tile_faces(image)
        merged = _merge(found)
        # Remember the outcome: the next frame decides how long to wait before
        # hunting again, so a far student keeps a live box and an empty room stays cheap.
        self._last_hunt_found = bool(merged)
        return merged

    def _hunt_due(self) -> bool:
        now = time.monotonic()
        wait_ms = config.FACE_HUNT_RETRY_MS if self._last_hunt_found else config.FACE_HUNT_COOLDOWN_MS
        if now - self._last_hunt < wait_ms / 1000.0:
            return False
        self._last_hunt = now
        return True

    def detect_in_bytes(self, image_bytes: bytes, embed: bool = True) -> tuple[np.ndarray, list[Face], int, int]:
        """Decode, optionally downscale, detect. Boxes come back in original pixels."""
        original = _decode(image_bytes)
        work, scale = _resized(original, config.INFER_SIZE)
        faces = self.detect(work, embed=embed)
        hunted = not faces and self._hunt_available
        if hunted:
            faces = self.hunt(work)
        if scale != 1.0:
            inverse = 1.0 / scale
            faces = [
                Face((int(f.box[0] * inverse), int(f.box[1] * inverse),
                      int(f.box[2] * inverse), int(f.box[3] * inverse)),
                     f.score, f.embedding, f.quality, f.origin)
                for f in faces
            ]
            # Embeddings were taken on the downscaled image; that is the
            # accepted speed/accuracy trade-off for the kiosk.
        return original, faces, original.shape[1], original.shape[0]

    @property
    def _hunt_available(self) -> bool:
        return self._hunt is not None and self._hunt_due()

    def encode_single_face(self, image_bytes: bytes) -> np.ndarray:
        """Enrollment path: exactly one clearly visible face is required."""
        _, faces, _, _ = self.detect_in_bytes(image_bytes, embed=True)
        usable = [face for face in faces if face.embedding is not None]
        if not usable:
            raise ValueError("No face detected. Move closer to the camera and face it squarely.")
        if len(usable) > 1:
            raise ValueError(f"{len(usable)} faces detected. Enrollment needs exactly one person in frame.")
        return usable[0].embedding

    # ------------------------------------------------------------- embedding
    def _run_recognition(self, crop_bgr: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            crop_bgr, scalefactor=1.0 / 127.5, size=(112, 112),
            mean=(127.5, 127.5, 127.5), swapRB=True, crop=False,
        )
        output = self._session.run(None, {self._input_name: blob.astype(np.float32)})[0][0]
        return l2_normalize(output)


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        return vector.astype(np.float32)
    return (vector / norm).astype(np.float32)


def _overlap(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    shared = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    area = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - shared
    return shared / area if area > 0 else 0.0


def _merge(faces: list[Face]) -> list[Face]:
    """Drop the duplicates the tiles produce where two tiles saw the same face."""
    kept: list[Face] = []
    for face in sorted(faces, key=lambda item: -item.score):
        if all(_overlap(face.box, other.box) < 0.35 for other in kept):
            kept.append(face)
    kept.sort(key=lambda item: (item.box[2] - item.box[0]) * (item.box[3] - item.box[1]), reverse=True)
    return kept[: config.FACE_MAX_FACES]


def align(image: np.ndarray, landmarks: np.ndarray, size: int = 112) -> np.ndarray | None:
    """Affine-warp a detected face onto the 112x112 ArcFace template."""
    try:
        points = landmarks[list(YUNET_TO_TEMPLATE)].astype(np.float32)
        matrix, _ = cv2.estimateAffinePartial2D(points, ARCFACE_TEMPLATE, method=cv2.LMEDS)
        if matrix is None:
            return _fallback_crop(image, landmarks, size)
        return cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    except cv2.error:
        return _fallback_crop(image, landmarks, size)


def _fallback_crop(image: np.ndarray, landmarks: np.ndarray, size: int) -> np.ndarray:
    xs, ys = landmarks[:, 0], landmarks[:, 1]
    pad = max(np.ptp(xs), np.ptp(ys)) * 0.35
    x1 = max(0, int(xs.min() - pad))
    x2 = min(image.shape[1], int(xs.max() + pad))
    y1 = max(0, int(ys.min() - pad))
    y2 = min(image.shape[0], int(ys.max() + pad))
    if x2 <= x1 or y2 <= y1:
        return None
    return cv2.resize(image[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_LINEAR)


def _quality(image: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Blur measure for the face crop: variance of the Laplacian, normalised."""
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    if crop.size == 0 or min(crop.shape[:2]) < 20:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return round(min(1.0, sharpness / 300.0), 3)


def match(query: np.ndarray, gallery_ids: list[int], gallery: np.ndarray,
          threshold: float, ambiguity_margin: float = config.FACE_AMBIGUITY_MARGIN):
    """Return (student_row_id, similarity, second_best_similarity) or None."""
    if gallery.size == 0 or query is None:
        return None
    similarities = gallery @ l2_normalize(query)
    order = np.argsort(similarities)[::-1]
    best_index = int(order[0])
    best = float(similarities[best_index])
    if best < threshold:
        return None

    # The second-best must come from a *different* student: extra poses of the
    # same student would otherwise read as an ambiguous match.
    second = 0.0
    for index in order[1:]:
        if gallery_ids[int(index)] != gallery_ids[best_index]:
            second = float(similarities[int(index)])
            break
    if second and best - second < ambiguity_margin:
        return None
    return gallery_ids[best_index], best, second


def draw_face_box(image: np.ndarray, face: Face, label: str, known: bool) -> None:
    x1, y1, x2, y2 = face.box
    color = FACE_COLOR if known else UNKNOWN_COLOR
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    if label:
        cv2.putText(image, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2, cv2.LINE_AA)

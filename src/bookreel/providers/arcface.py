"""Face identity, measured rather than assumed.

The design's identity lock is only worth having if it can be scored, and this is
what does the scoring: ArcFace embeddings via InsightFace, running locally on
CPU/CoreML at no cost.

The important behaviour here is what happens when there is no face. Most shots
in a film do not show one -- an establishing wide, a pair of hands, a boat on
the water -- and an embedder that returns something anyway would make the
identity gate fail those shots for no reason. So "no face found" is reported as
exactly that, and the gate decides whether a face was owed.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any, Sequence

# The largest face is the subject; anything much smaller is background.
MIN_FACE_FRACTION = 0.004


class ArcFaceEmbedder:
    """A `FaceEmbedder` backed by InsightFace."""

    name = "arcface"

    def __init__(
        self,
        *,
        model: str = "buffalo_l",
        det_size: tuple[int, int] = (640, 640),
        providers: Sequence[str] | None = None,
    ) -> None:
        self.model = model
        self.det_size = det_size
        self.providers = list(providers) if providers else ["CPUExecutionProvider"]
        self._app: Any = None
        self._lock = threading.Lock()
        self.detected = 0
        self.missed = 0

    # -- lifecycle ---------------------------------------------------------

    def prepare(self) -> None:
        """Load the model. ~330 MB on first use, then cached in ~/.insightface."""
        if self._app is not None:
            return
        with self._lock:
            if self._app is not None:
                return
            from insightface.app import FaceAnalysis

            app = FaceAnalysis(name=self.model, providers=self.providers)
            app.prepare(ctx_id=-1, det_size=self.det_size)
            self._app = app

    def availability(self) -> tuple[bool, str]:
        try:
            self.prepare()
        except Exception as exc:  # noqa: BLE001 -- any failure means fall back
            return False, f"InsightFace unavailable ({type(exc).__name__}: {exc})"
        return True, f"ArcFace ready ({self.model})"

    # -- embedding ---------------------------------------------------------

    def measure(self, image: Path | str) -> tuple[list[float], float]:
        """The largest face's embedding, and how much of the frame it fills.

        The second number matters: identity scores fall off with face size, so
        a wide shot cannot be judged against the same threshold as a close-up.
        Returns an empty embedding and zero area when there is no face.
        """
        self.prepare()
        import cv2

        frame = cv2.imread(str(image))
        if frame is None:
            self.missed += 1
            return [], 0.0

        faces = self._app.get(frame)
        if not faces:
            self.missed += 1
            return [], 0.0

        height, width = frame.shape[:2]
        area = float(height * width) or 1.0
        largest = max(faces, key=lambda face: _box_area(face.bbox))
        fraction = _box_area(largest.bbox) / area
        if fraction < MIN_FACE_FRACTION:
            self.missed += 1
            return [], fraction

        self.detected += 1
        vector = getattr(largest, "normed_embedding", None)
        if vector is None:
            vector = _normalise(list(largest.embedding))
        return [float(value) for value in vector], fraction

    def embed(self, image: Path | str) -> list[float]:
        """The largest face in the frame, or an empty list if there is none.

        Empty is a real answer, not a failure. A wide shot of a harbour has no
        face to be inconsistent with.
        """
        self.prepare()
        import cv2

        frame = cv2.imread(str(image))
        if frame is None:
            self.missed += 1
            return []

        faces = self._app.get(frame)
        if not faces:
            self.missed += 1
            return []

        height, width = frame.shape[:2]
        area = float(height * width) or 1.0
        largest = max(faces, key=lambda face: _box_area(face.bbox))
        if _box_area(largest.bbox) / area < MIN_FACE_FRACTION:
            # A face this small carries no identity worth scoring.
            self.missed += 1
            return []

        self.detected += 1
        vector = getattr(largest, "normed_embedding", None)
        if vector is None:
            vector = _normalise(list(largest.embedding))
        return [float(value) for value in vector]

    def crop_face(
        self, image: Path | str, out: Path | str, *, margin: float = 0.7
    ) -> bool:
        """Write a square crop around the largest face. False if there is none.

        This is what an identity adapter should be conditioned on. Given a whole
        portrait it also absorbs the backdrop, so a reference shot against plain
        grey drags that grey into every scene it steers -- which is what stops a
        kitchen from being a kitchen. Cropping to the head leaves the adapter
        with the person and nothing else.

        The margin widens the detector's box, which covers only the features,
        until it holds the hair and jaw as well.
        """
        self.prepare()
        import cv2

        frame = cv2.imread(str(image))
        if frame is None:
            return False
        faces = self._app.get(frame)
        if not faces:
            return False

        largest = max(faces, key=lambda face: _box_area(face.bbox))
        left, top, right, bottom = (float(value) for value in largest.bbox[:4])
        centre_x, centre_y = (left + right) / 2, (top + bottom) / 2
        half = max(right - left, bottom - top) * (1.0 + margin) / 2

        height, width = frame.shape[:2]
        # Keep the crop square and inside the frame, shrinking rather than
        # padding so the adapter never sees invented pixels.
        half = min(half, centre_x, centre_y, width - centre_x, height - centre_y)
        if half < 24:
            return False

        x0, y0 = int(centre_x - half), int(centre_y - half)
        x1, y1 = int(centre_x + half), int(centre_y + half)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        return bool(cv2.imwrite(str(out), frame[y0:y1, x0:x1]))

    def similarity(self, a: Sequence[float], b: Sequence[float]) -> float:
        """Cosine similarity. Zero when either side has no face."""
        if not a or not b:
            return 0.0
        return round(_cosine(a, b), 4)

    def describe(self) -> str:
        seen = self.detected + self.missed
        if not seen:
            return "no frames inspected"
        return f"{self.detected}/{seen} frames had a usable face"


def _box_area(bbox: Sequence[float]) -> float:
    left, top, right, bottom = bbox[:4]
    return max(0.0, float(right - left)) * max(0.0, float(bottom - top))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _normalise(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in values)) or 1.0
    return [value / norm for value in values]


def resolve_face_embedder(**kwargs: Any) -> tuple[ArcFaceEmbedder | None, str]:
    """Return a real face embedder, or None plus why not."""
    embedder = ArcFaceEmbedder(**kwargs)
    ok, reason = embedder.availability()
    return (embedder, reason) if ok else (None, reason)

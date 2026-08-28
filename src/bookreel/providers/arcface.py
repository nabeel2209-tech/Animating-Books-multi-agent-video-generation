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

"""The Studio: everything a node needs that cannot live in graph state.

The bible, the cache and the backends are handles to things on disk or to
network clients. Putting them in graph state would mean checkpointing them on
every superstep, so nodes close over a Studio instead and state carries only
paths, queues and append-only facts.
"""

from __future__ import annotations

import threading
from pathlib import Path

from ..bible.store import Bible
from ..cache import AssetCache
from ..providers.base import Backends
from ..providers.fake import local_backends
from ..providers.arcface import resolve_face_embedder
from ..providers.comfy import DEFAULT_CHECKPOINT, resolve_image_backend
from ..providers.ollama import DEFAULT_MODEL, resolve_llm
from ..providers.piper import resolve_speech
from .gates import RetryPolicy
from .state import Budget, Charge


class Studio:
    def __init__(
        self,
        run_dir: Path | str,
        *,
        backends: Backends | None = None,
        policy: RetryPolicy | None = None,
        candidates: int = 8,
        auto_approve: bool = False,
        model: str | None = DEFAULT_MODEL,
        host: str | None = None,
        image_backend: str = "auto",
        comfy_host: str | None = None,
        checkpoint: str = DEFAULT_CHECKPOINT,
        face_backend: str = "auto",
        speech_backend: str = "auto",
        casting: bool = True,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.bible = Bible(self.run_dir / "bible")
        self.cache = AssetCache(self.run_dir / "cache")
        self.backends = backends or local_backends()
        self.policy = policy or RetryPolicy()
        # Generating a handful and picking beats one careful attempt.
        self.candidates = candidates
        self.auto_approve = auto_approve
        self.ledger = Ledger()

        # Resolved once per run. None means every refinement pass is a no-op
        # and the rule-based baseline stands.
        if model is None:
            self.llm, self.llm_status = None, "model disabled for this run"
        else:
            kwargs = {"host": host} if host else {}
            self.llm, self.llm_status = resolve_llm(model, **kwargs)
        if self.backends.llm is None or model is None:
            self.backends.llm = self.llm

        # A real image engine if one is running, the local placeholder renderer
        # otherwise. A missing engine makes the pictures worse; the pipeline,
        # its gates and its timings are unaffected.
        self.casting = casting
        self.image_status = "local placeholder renderer"
        self.face_status = "placeholder face model"
        self.speech_status = "placeholder tone generator"
        if image_backend in ("auto", "comfy"):
            kwargs = {"host": comfy_host} if comfy_host else {}
            engine, reason = resolve_image_backend(checkpoint=checkpoint, **kwargs)
            if engine is not None:
                self.backends.image = engine
                self.image_status = reason
            elif image_backend == "comfy":
                raise RuntimeError(f"--image-backend comfy was asked for but {reason}")
            else:
                self.image_status = f"local placeholder renderer -- {reason}"

        # A real embedder makes the identity gate mean something. The
        # placeholder one reads identity out of PNG metadata that only the
        # placeholder renderer writes, so it is useless against real images.
        if face_backend in ("auto", "arcface"):
            embedder, reason = resolve_face_embedder()
            if embedder is not None:
                self.backends.face = embedder
                self.face_status = reason
            elif face_backend == "arcface":
                raise RuntimeError(f"--face-backend arcface was asked for but {reason}")
            else:
                self.face_status = f"placeholder face model -- {reason}"

        # Without this the film has no voice at all: the placeholder writes a
        # tone of the right length, so every duration and cue is correct and
        # nothing is actually said.
        if speech_backend in ("auto", "piper"):
            voice, reason = resolve_speech()
            if voice is not None:
                self.backends.speech = voice
                self.speech_status = reason
            elif speech_backend == "piper":
                raise RuntimeError(f"--speech-backend piper was asked for but {reason}")
            else:
                self.speech_status = f"placeholder tone generator -- {reason}"

    @property
    def checkpoint_path(self) -> Path:
        return self.run_dir / "checkpoints.sqlite"

    def reload(self) -> None:
        """Re-read the bible from disk after another process wrote to it."""
        self.bible = Bible(self.run_dir / "bible")


class Ledger:
    """A live spend counter shared by the parallel scene branches.

    Graph state only merges at a barrier, so a cap checked there can only
    notice an overrun after it has been paid for. Branches consult this while
    they are still spending.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._charges: list[Charge] = []

    def add(self, charge: Charge) -> None:
        with self._lock:
            self._charges.append(charge)

    def breach(self, budget: Budget) -> str | None:
        with self._lock:
            return budget.exceeded_by(list(self._charges))

    def reset(self) -> None:
        with self._lock:
            self._charges.clear()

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
from ..providers.ollama import DEFAULT_MODEL, resolve_llm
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

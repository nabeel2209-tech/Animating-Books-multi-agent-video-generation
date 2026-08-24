"""Reading and writing the Story Bible.

Records live as individual JSON files so that a revision is a diff a human can
read, and so that changing one character's costume invalidates only the shots
that actually depend on that character.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Mapping, TypeVar

from pydantic import BaseModel, ConfigDict

from ..hashing import content_hash, file_hash
from .models import RECORD_TYPES, Meta, Record

R = TypeVar("R", bound=Record)


class RecordNotFound(KeyError):
    pass


class RevEntry(BaseModel):
    """One line of the audit log. Answers 'who changed this, and why'."""
    model_config = ConfigDict(extra="forbid")

    at: datetime
    kind: str
    id: str
    rev: int
    by: str
    reason: str
    hash: str


class Bible:
    """The shared state every agent reads and writes.

    Records are held in memory (a novel's worth is a few megabytes) and flushed
    to disk on write, so agents can query freely without paying for I/O.
    """

    HISTORY = "_history.jsonl"

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        # put() reads the current record before writing, so parallel scene
        # branches must not interleave or a revision would be lost.
        self._lock = threading.RLock()
        self._records: dict[str, dict[str, Record]] = {k: {} for k in RECORD_TYPES}
        if self.root.exists():
            self._load()

    # -- lifecycle ---------------------------------------------------------

    @classmethod
    def create(
        cls,
        root: Path | str,
        *,
        title: str,
        source_path: Path | str | None = None,
        by: str = "system",
    ) -> "Bible":
        root = Path(root)
        if (root / "meta.json").exists():
            raise FileExistsError(f"a bible already exists at {root}")
        root.mkdir(parents=True, exist_ok=True)
        bible = cls(root)
        meta = Meta(id="meta", title=title)
        if source_path is not None:
            source = Path(source_path)
            text = source.read_text(encoding="utf-8")
            meta.source_path = str(source)
            meta.source_hash = file_hash(source)
            meta.source_words = len(text.split())
        bible.put(meta, by=by, reason="bible created")
        return bible

    def _load(self) -> None:
        for kind, model in RECORD_TYPES.items():
            for path in self._paths_for(kind):
                record = model.model_validate_json(path.read_text(encoding="utf-8"))
                self._records[kind][record.id] = record

    def _paths_for(self, kind: str) -> Iterator[Path]:
        if kind == "meta":
            path = self.root / "meta.json"
            if path.exists():
                yield path
            return
        folder = self.root / kind
        if folder.exists():
            yield from sorted(folder.glob("*.json"))

    def _path(self, kind: str, record_id: str) -> Path:
        if kind == "meta":
            return self.root / "meta.json"
        return self.root / kind / f"{record_id}.json"

    # -- reads -------------------------------------------------------------

    @property
    def meta(self) -> Meta:
        return self.get(Meta, "meta")

    def get(self, model: type[R], record_id: str) -> R:
        """Return a *copy*. The store owns its records; callers get their own.

        Handing out the stored object would make `put` compare a record against
        itself -- the hash would always match, the write would be skipped, and
        an agent's edit would vanish without an error. It would also let one
        parallel branch see another's half-finished mutations.
        """
        try:
            record = self._records[model.kind][record_id]
        except KeyError as exc:
            raise RecordNotFound(f"{model.kind}/{record_id}") from exc
        return record.model_copy(deep=True)  # type: ignore[return-value]

    def find(self, model: type[R], record_id: str) -> R | None:
        record = self._records[model.kind].get(record_id)
        return record.model_copy(deep=True) if record else None  # type: ignore[return-value]

    def all(self, model: type[R]) -> list[R]:
        """Every record of a kind, ordered by `index` when the kind has one."""
        records = [record.model_copy(deep=True) for record in self._records[model.kind].values()]
        if records and hasattr(records[0], "index"):
            records.sort(key=lambda r: (getattr(r, "scene_id", ""), r.index))
        else:
            records.sort(key=lambda r: r.id)
        return records  # type: ignore[return-value]

    def count(self, model: type[Record]) -> int:
        return len(self._records[model.kind])

    def exists(self, model: type[Record], record_id: str) -> bool:
        return record_id in self._records[model.kind]

    # -- writes ------------------------------------------------------------

    def put(self, record: R, *, by: str, reason: str = "") -> R:
        """Persist a record, bumping its revision only if the content changed.

        Idempotence matters more than it looks: agents are retried, and a retry
        that produces the same answer must not invalidate every asset derived
        from that record.
        """
        with self._lock:
            existing = self._records[record.kind].get(record.id)
            incoming_hash = record.content_hash()
            if existing is not None and existing.content_hash() == incoming_hash:
                return existing.model_copy(deep=True)  # type: ignore[return-value]

            record.rev = (existing.rev + 1) if existing else 1
            record.updated_by = by
            record.updated_at = datetime.now(timezone.utc)

            path = self._path(record.kind, record.id)
            path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write(path, record.model_dump_json(indent=2) + "\n")

            self._records[record.kind][record.id] = record.model_copy(deep=True)
            self._append_history(
                RevEntry(
                    at=record.updated_at, kind=record.kind, id=record.id,
                    rev=record.rev, by=by, reason=reason, hash=incoming_hash,
                )
            )
            return record

    def put_many(self, records: list[R], *, by: str, reason: str = "") -> list[R]:
        return [self.put(record, by=by, reason=reason) for record in records]

    def delete(self, model: type[Record], record_id: str, *, by: str, reason: str = "") -> bool:
        """Remove a record, recording the removal like any other change."""
        with self._lock:
            existing = self._records[model.kind].pop(record_id, None)
            if existing is None:
                return False
            self._path(model.kind, record_id).unlink(missing_ok=True)
            self._append_history(
                RevEntry(
                    at=datetime.now(timezone.utc), kind=model.kind, id=record_id,
                    rev=existing.rev + 1, by=by,
                    reason=reason or "deleted", hash="",
                )
            )
            return True

    def _append_history(self, entry: RevEntry) -> None:
        with self._lock, open(self.root / self.HISTORY, "a", encoding="utf-8") as handle:
            handle.write(entry.model_dump_json() + "\n")

    def history(self, kind: str | None = None, record_id: str | None = None) -> list[RevEntry]:
        path = self.root / self.HISTORY
        if not path.exists():
            return []
        entries = [
            RevEntry.model_validate_json(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if kind is not None:
            entries = [e for e in entries if e.kind == kind]
        if record_id is not None:
            entries = [e for e in entries if e.id == record_id]
        return entries

    # -- hashing / dependency tracking -------------------------------------

    def hash_of(self, model: type[Record], record_id: str) -> str:
        return self.get(model, record_id).content_hash()

    def input_hash_of(self, model: type[Record], record_id: str) -> str:
        return self.get(model, record_id).input_hash()

    def deps(self, **refs: Record | None) -> dict[str, str]:
        """Build a cache dependency map from records.

        Called as `bible.deps(shot=shot, location=loc, style=meta.style)`; the
        role name is part of the key, so reordering cannot change it.
        """
        out: dict[str, str] = {}
        for role, ref in refs.items():
            if ref is None:
                continue
            if isinstance(ref, Record):
                out[role] = ref.input_hash()
            elif isinstance(ref, BaseModel):
                out[role] = content_hash(ref.model_dump(mode="json"))
            else:
                out[role] = content_hash(ref)
        return out

    # -- source text -------------------------------------------------------

    def source_text(self) -> str:
        meta = self.meta
        if not meta.source_path:
            raise FileNotFoundError("this bible has no source text attached")
        return Path(meta.source_path).read_text(encoding="utf-8")

    def __repr__(self) -> str:
        counts = ", ".join(
            f"{kind}={len(records)}"
            for kind, records in self._records.items()
            if records
        )
        return f"<Bible {self.root.name} {counts}>"


def _atomic_write(path: Path, text: str) -> None:
    """Write via a temp file and rename, so a crash never leaves a half record."""
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    )
    try:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        os.replace(handle.name, path)
    except BaseException:
        handle.close()
        Path(handle.name).unlink(missing_ok=True)
        raise

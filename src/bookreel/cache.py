"""Content-addressed asset cache.

Every generated asset is keyed by the hash of the bible records that produced
it, so a re-run after a script tweak regenerates only the shots whose inputs
actually changed. Image-to-video is roughly 95% of the spend on a real run; this
is the difference between a director's note costing pennies and costing a
re-render of the film.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from pydantic import BaseModel, ConfigDict

from .hashing import combine_hashes, short


class CacheEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    kind: str
    path: str
    bytes: int
    created_at: datetime
    meta: dict[str, Any] = {}

    @property
    def file(self) -> Path:
        return Path(self.path)


class CacheStats(BaseModel):
    hits: int = 0
    misses: int = 0

    @property
    def total(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.total if self.total else 0.0


class AssetCache:
    """Maps a dependency fingerprint to a file on disk.

    The key is derived from *named* dependency hashes plus generation params, so
    two shots that genuinely share inputs share an asset, and a shot whose
    character record changed does not.
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.objects = self.root / "objects"
        self.index_path = self.root / "index.json"
        self.objects.mkdir(parents=True, exist_ok=True)
        self.stats = CacheStats()
        # Scenes render in parallel, so index mutation and flush are guarded.
        self._lock = threading.RLock()
        self._index: dict[str, CacheEntry] = {}
        if self.index_path.exists():
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            self._index = {k: CacheEntry.model_validate(v) for k, v in raw.items()}

    # -- keys --------------------------------------------------------------

    @staticmethod
    def key(kind: str, deps: Mapping[str, str], params: Mapping[str, Any] | None = None) -> str:
        return combine_hashes(kind, deps, params or {})

    # -- lookup ------------------------------------------------------------

    def get(self, key: str) -> CacheEntry | None:
        with self._lock:
            entry = self._index.get(key)
            if entry is None:
                return None
            if not entry.file.exists():
                # The index outlived the object: treat as a miss and rebuild.
                self._index.pop(key, None)
                self._flush()
                return None
            return entry

    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None

    # -- the ergonomic path ------------------------------------------------

    def produce(
        self,
        *,
        kind: str,
        deps: Mapping[str, str],
        params: Mapping[str, Any] | None = None,
        ext: str,
        build: Callable[[Path], Mapping[str, Any] | None],
    ) -> CacheEntry:
        """Return a cached asset, or build it and cache the result.

        `build` receives a temp path to write to and may return metadata to
        store alongside the asset (a measured duration, a quality score). It is
        never called on a hit, which is the whole point.
        """
        key = self.key(kind, deps, params)
        hit = self.get(key)
        if hit is not None:
            with self._lock:
                self.stats.hits += 1
            return hit

        with self._lock:
            self.stats.misses += 1
        staging = Path(tempfile.mkdtemp(dir=self.root, prefix="build-"))
        try:
            scratch = staging / f"asset{ext}"
            meta = build(scratch) or {}
            if not scratch.exists():
                raise RuntimeError(f"{kind} builder wrote nothing to {scratch}")
            return self._commit(key, kind, scratch, ext, dict(meta))
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def put(
        self,
        key: str,
        kind: str,
        source: Path | str,
        *,
        meta: Mapping[str, Any] | None = None,
    ) -> CacheEntry:
        source = Path(source)
        return self._commit(key, kind, source, source.suffix, dict(meta or {}), copy=True)

    def _commit(
        self,
        key: str,
        kind: str,
        scratch: Path,
        ext: str,
        meta: dict[str, Any],
        *,
        copy: bool = False,
    ) -> CacheEntry:
        shard = self.objects / key[:2]
        shard.mkdir(parents=True, exist_ok=True)
        final = shard / f"{key}{ext}"
        if copy:
            shutil.copy2(scratch, final)
        else:
            os.replace(scratch, final)

        entry = CacheEntry(
            key=key, kind=kind, path=str(final),
            bytes=final.stat().st_size,
            created_at=datetime.now(timezone.utc), meta=meta,
        )
        with self._lock:
            self._index[key] = entry
            self._flush()
        return entry

    def _flush(self) -> None:
        """Rewrite the index atomically under a uniquely named temp file.

        A fixed temp name races: two branches flushing at once would have one
        rename a file the other was still writing.
        """
        payload = {k: json.loads(v.model_dump_json()) for k, v in self._index.items()}
        handle = tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.root, delete=False, suffix=".idx"
        )
        try:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(handle.name, self.index_path)
        except BaseException:
            handle.close()
            Path(handle.name).unlink(missing_ok=True)
            raise

    # -- reporting ---------------------------------------------------------

    def by_kind(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self._index.values():
            counts[entry.kind] = counts.get(entry.kind, 0) + 1
        return dict(sorted(counts.items()))

    def total_bytes(self) -> int:
        return sum(entry.bytes for entry in self._index.values())

    def __len__(self) -> int:
        return len(self._index)

    def __repr__(self) -> str:
        return (
            f"<AssetCache {len(self._index)} objects, "
            f"{self.total_bytes() / 1e6:.1f} MB, "
            f"hit rate {self.stats.hit_rate:.0%}>"
        )

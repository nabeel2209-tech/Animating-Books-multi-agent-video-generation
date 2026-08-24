"""Canonical serialisation and content hashing.

Every consistency guarantee in this pipeline reduces to one question: did the
inputs that produced this asset change? That question is only answerable if two
semantically identical records always serialise to identical bytes, so the
canonical form here is the single source of truth for equality.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping

# Fields that describe *when and by whom* a record was written, never *what it
# says*. Re-saving an unchanged record must not invalidate downstream assets, so
# these are stripped before hashing.
VOLATILE_FIELDS = frozenset({"rev", "updated_at", "updated_by", "reason"})


def canonical_json(value: Any, *, strip_volatile: bool = False) -> str:
    """Serialise to a stable string: sorted keys, no insignificant whitespace."""
    return json.dumps(
        _prepare(value, strip_volatile),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_fallback,
    )


def content_hash(value: Any, *, strip_volatile: bool = True) -> str:
    """Hash of a record's semantic content. Bookkeeping fields are excluded."""
    payload = canonical_json(value, strip_volatile=strip_volatile)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def combine_hashes(kind: str, deps: Mapping[str, str], params: Mapping[str, Any]) -> str:
    """Derive one key from a set of dependency hashes plus generation params.

    `deps` maps a role name ("character:elena", "location") to that record's
    content hash. Naming the role rather than positioning it means reordering
    dependencies cannot silently change the key.
    """
    return content_hash(
        {"kind": kind, "deps": dict(sorted(deps.items())), "params": params},
        strip_volatile=False,
    )


def file_hash(path: Any, *, chunk: int = 1 << 20) -> str:
    """Hash file bytes. Used for source texts and generated media."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def short(hexdigest: str, length: int = 12) -> str:
    return hexdigest[:length]


def _prepare(value: Any, strip_volatile: bool) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _prepare(item, strip_volatile)
            for key, item in value.items()
            if not (strip_volatile and key in VOLATILE_FIELDS)
        }
    if isinstance(value, (list, tuple)):
        return [_prepare(item, strip_volatile) for item in value]
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        return value
    return list(value)


def _fallback(value: Any) -> Any:
    """Last resort for types json cannot reach: pydantic models, dates, paths."""
    for attr in ("model_dump", "isoformat", "__fspath__"):
        method = getattr(value, attr, None)
        if callable(method):
            return method()
    return str(value)

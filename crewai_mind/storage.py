"""A CrewAI memory ``StorageBackend`` that mirrors every memory into MIND.

CrewAI's unified ``Memory`` searches its storage by embedding vector. MIND's
public API is text-in, so ``MindStorage`` is write-through: a local CrewAI
backend (LanceDB by default) answers the vector protocol, and every record a
crew saves is also stored in MIND as a private entry. Updates and deletes are
propagated, so MIND holds the same memories the crew does, where every other
agent and app connected to MIND (Claude, Cursor, Daebot, n8n...) can find them.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

from crewai.memory.types import MemoryRecord, ScopeInfo

from crewai_mind.client import MindClient

if TYPE_CHECKING:
    from crewai.memory.storage.backend import StorageBackend

logger = logging.getLogger(__name__)

MIND_ID_KEY = "mind_entry_id"
"""Metadata key under which the local record keeps its MIND entry id."""

_PAGE = 500
_TITLE_LEN = 80


def _default_local(local: Union[StorageBackend, str, Path, None]) -> StorageBackend:
    if local is not None and not isinstance(local, (str, Path)):
        return local
    from crewai.memory.storage.lancedb_storage import LanceDBStorage

    return LanceDBStorage() if local is None else LanceDBStorage(path=local)


def _title(content: str) -> str:
    line = " ".join(content.split())
    return line if len(line) <= _TITLE_LEN else line[: _TITLE_LEN - 3].rstrip() + "..."


def _tag(value: str) -> str:
    return value.strip().strip("/").replace("/", "-").lower()


class MindStorage:
    """Write-through CrewAI memory storage backed by MIND.

    Use it as ``Memory(storage=MindStorage())``, or call
    :func:`register_mind_storage` once and use ``Memory(storage="mind")``.

    Args:
        client: A :class:`MindClient`. Built from ``api_key``/``base_url`` (or
            the ``MIND_API_KEY`` environment variable) when omitted.
        api_key: MIND API key, used when ``client`` is omitted.
        base_url: MIND API base URL, used when ``client`` is omitted.
        local: The local vector backend that answers searches. A
            ``StorageBackend`` instance, a directory path for LanceDB, or
            ``None`` for CrewAI's default LanceDB location.
        tags: Tags added to every MIND entry (default ``["crewai"]``).
            Record categories and the scope are added as tags too.
        folder: MIND folder (id, name or "Parent/Child" path) for entries.
            Omit and MIND files them.
        mirror_deletes: Delete the MIND entry when the crew deletes, updates
            or resets a memory (default ``True``).
        fail_open: When MIND is unreachable, log a warning and keep the
            crew running on local memory (default ``True``). Set ``False``
            to raise instead.
    """

    def __init__(
        self,
        client: Optional[MindClient] = None,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        local: Union[StorageBackend, str, Path, None] = None,
        tags: Optional[Iterable[str]] = None,
        folder: Optional[str] = None,
        mirror_deletes: bool = True,
        fail_open: bool = True,
    ) -> None:
        self.client = client or MindClient(api_key=api_key, base_url=base_url)
        self.local = _default_local(local)
        self.tags = list(tags) if tags is not None else ["crewai"]
        self.folder = folder
        self.mirror_deletes = mirror_deletes
        self.fail_open = fail_open

    def __repr__(self) -> str:
        return f"MindStorage(client={self.client!r}, local={type(self.local).__name__})"

    def __getattr__(self, name: str) -> Any:
        # Optional backend extras (touch_records, close, optimize...) go to the
        # local store. Guard "local" itself so a half-built instance can't recurse.
        if name == "local":
            raise AttributeError(name)
        return getattr(self.local, name)

    # -- MIND mirror ----------------------------------------------------------
    def _guard(self, action: str, exc: Exception) -> None:
        if not self.fail_open:
            raise exc
        logger.warning("crewai-mind: MIND %s failed, continuing on local memory: %s", action, exc)

    def _entry_body(self, record: MemoryRecord) -> dict[str, Any]:
        tags = [*self.tags, *record.categories]
        scope = _tag(record.scope or "")
        if scope:
            tags.append(f"scope-{scope}")
        tags = list(dict.fromkeys(t for t in (_tag(x) for x in tags) if t))
        return {"title": _title(record.content), "tags": tags, "folder": self.folder}

    def _push(self, record: MemoryRecord) -> MemoryRecord:
        """Store ``record`` in MIND; return a copy carrying the MIND entry id."""
        try:
            res = self.client.create_entry(record.content, **self._entry_body(record))
        except Exception as exc:  # noqa: BLE001 - network, auth, 5xx: all fail open
            self._guard("save", exc)
            return record
        res = res if isinstance(res, dict) else {}
        entry_id = res.get("entry_id") or res.get("id")
        if not entry_id:
            return record
        return record.model_copy(update={"metadata": {**record.metadata, MIND_ID_KEY: entry_id}})

    def _drop(self, entry_ids: Iterable[str]) -> None:
        if not self.mirror_deletes:
            return
        for entry_id in entry_ids:
            try:
                self.client.delete_entry(entry_id)
            except Exception as exc:  # noqa: BLE001
                self._guard("delete", exc)

    def _mind_ids(self, scope_prefix: Optional[str] = None) -> dict[str, str]:
        """Map local record id -> MIND entry id for every mirrored local record."""
        ids: dict[str, str] = {}
        offset = 0
        while True:
            page = self.local.list_records(scope_prefix=scope_prefix, limit=_PAGE, offset=offset)
            for rec in page:
                mind_id = rec.metadata.get(MIND_ID_KEY)
                if mind_id:
                    ids[rec.id] = str(mind_id)
            if len(page) < _PAGE:
                return ids
            offset += _PAGE

    # -- StorageBackend protocol ---------------------------------------------
    def save(self, records: list[MemoryRecord]) -> None:
        self.local.save([self._push(r) for r in records])

    def search(
        self,
        query_embedding: list[float],
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
        limit: int = 10,
        min_score: float = 0.0,
    ) -> list[tuple[MemoryRecord, float]]:
        return self.local.search(
            query_embedding,
            scope_prefix=scope_prefix,
            categories=categories,
            metadata_filter=metadata_filter,
            limit=limit,
            min_score=min_score,
        )

    def delete(
        self,
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        record_ids: list[str] | None = None,
        older_than: datetime | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> int:
        # Snapshot which records are mirrored, let the local backend apply its own
        # matching rules, then remove from MIND exactly the records that vanished.
        if not self.mirror_deletes:
            before: dict[str, str] = {}
        elif record_ids and not (categories or metadata_filter):
            before = {}
            for rid in record_ids:
                rec = self.local.get_record(rid)
                if rec is not None and rec.metadata.get(MIND_ID_KEY):
                    before[rid] = str(rec.metadata[MIND_ID_KEY])
        else:
            before = self._mind_ids()
        deleted = self.local.delete(
            scope_prefix=scope_prefix,
            categories=categories,
            record_ids=record_ids,
            older_than=older_than,
            metadata_filter=metadata_filter,
        )
        if before and deleted:
            self._drop(mid for rid, mid in before.items() if self.local.get_record(rid) is None)
        return deleted

    def update(self, record: MemoryRecord) -> None:
        # MIND entries are immutable over the public API: replace the entry.
        old = self.local.get_record(record.id)
        old_id = (old.metadata.get(MIND_ID_KEY) if old else None) or record.metadata.get(
            MIND_ID_KEY
        )
        clean = record.model_copy(
            update={"metadata": {k: v for k, v in record.metadata.items() if k != MIND_ID_KEY}}
        )
        self.local.update(self._push(clean))
        if old_id:
            self._drop([str(old_id)])

    def get_record(self, record_id: str) -> MemoryRecord | None:
        return self.local.get_record(record_id)

    def list_records(
        self,
        scope_prefix: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[MemoryRecord]:
        return self.local.list_records(scope_prefix=scope_prefix, limit=limit, offset=offset)

    def get_scope_info(self, scope: str) -> ScopeInfo:
        return self.local.get_scope_info(scope)

    def list_scopes(self, parent: str = "/") -> list[str]:
        return self.local.list_scopes(parent)

    def list_categories(self, scope_prefix: str | None = None) -> dict[str, int]:
        return self.local.list_categories(scope_prefix)

    def count(self, scope_prefix: str | None = None) -> int:
        return self.local.count(scope_prefix)

    def reset(self, scope_prefix: str | None = None) -> None:
        before = self._mind_ids() if self.mirror_deletes else {}
        self.local.reset(scope_prefix)
        if before:
            self._drop(mid for rid, mid in before.items() if self.local.get_record(rid) is None)

    async def asave(self, records: list[MemoryRecord]) -> None:
        await asyncio.to_thread(self.save, records)

    async def asearch(
        self,
        query_embedding: list[float],
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
        limit: int = 10,
        min_score: float = 0.0,
    ) -> list[tuple[MemoryRecord, float]]:
        return await self.local.asearch(
            query_embedding,
            scope_prefix=scope_prefix,
            categories=categories,
            metadata_filter=metadata_filter,
            limit=limit,
            min_score=min_score,
        )

    async def adelete(
        self,
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        record_ids: list[str] | None = None,
        older_than: datetime | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> int:
        return await asyncio.to_thread(
            self.delete,
            scope_prefix=scope_prefix,
            categories=categories,
            record_ids=record_ids,
            older_than=older_than,
            metadata_filter=metadata_filter,
        )


def register_mind_storage(spec: str = "mind", **kwargs: Any) -> None:
    """Make ``Memory(storage="mind")`` use :class:`MindStorage`.

    Registers a CrewAI memory storage factory (``set_memory_storage_factory``).
    Other ``storage`` specs keep CrewAI's built-in behavior. ``kwargs`` are
    passed to :class:`MindStorage` for every ``Memory`` built afterwards.
    """
    from crewai.memory.storage.factory import set_memory_storage_factory

    def factory(value: str) -> Optional[MindStorage]:
        return MindStorage(**kwargs) if value == spec else None

    set_memory_storage_factory(factory)

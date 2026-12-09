from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from crewai.memory.storage.backend import StorageBackend
from crewai.memory.storage.factory import resolve_memory_storage, set_memory_storage_factory
from crewai.memory.storage.lancedb_storage import LanceDBStorage
from crewai.memory.types import MemoryRecord

from crewai_mind import MIND_ID_KEY, MindApiError, MindClient, MindStorage, register_mind_storage

DIM = 4


def rec(content: str, vec: list[float], **kw) -> MemoryRecord:
    return MemoryRecord(content=content, embedding=vec, **kw)


@pytest.fixture
def storage(client: MindClient, tmp_path) -> MindStorage:
    return MindStorage(client, local=str(tmp_path / "mem"))


def test_satisfies_crewai_protocol(storage: MindStorage) -> None:
    assert isinstance(storage, StorageBackend)
    assert isinstance(storage.local, LanceDBStorage)
    assert callable(storage.touch_records)  # optional extra delegated to local


def test_save_mirrors_to_mind(storage: MindStorage, fake_mind) -> None:
    r = rec(
        "Dana prefers morning meetings. " * 5,
        [1, 0, 0, 0],
        scope="/crew/sales",
        categories=["Preferences"],
    )
    storage.save([r])
    assert len(fake_mind.entries) == 1
    body = fake_mind.entries["e1"]
    assert body["content"] == r.content
    assert len(body["title"]) <= 80 and body["title"].endswith("...")
    assert body["tags"] == ["crewai", "preferences", "scope-crew-sales"]
    stored = storage.get_record(r.id)
    assert stored is not None and stored.metadata[MIND_ID_KEY] == "e1"


def test_search_uses_local_vectors(storage: MindStorage) -> None:
    storage.save([rec("a", [1, 0, 0, 0]), rec("b", [0, 1, 0, 0])])
    hits = storage.search([1, 0, 0, 0], limit=1)
    assert [r.content for r, _ in hits] == ["a"]
    assert storage.count() == 2


def test_delete_by_id_removes_mind_entry(storage: MindStorage, fake_mind) -> None:
    a, b = rec("a", [1, 0, 0, 0]), rec("b", [0, 1, 0, 0])
    storage.save([a, b])
    assert storage.delete(record_ids=[a.id]) == 1
    assert list(fake_mind.entries) == ["e2"]


def test_delete_by_category_and_age(storage: MindStorage, fake_mind) -> None:
    old = datetime.now() - timedelta(days=30)
    storage.save(
        [
            rec("old pref", [1, 0, 0, 0], categories=["pref"], created_at=old),
            rec("new pref", [0, 1, 0, 0], categories=["pref"]),
            rec("old fact", [0, 0, 1, 0], categories=["fact"], created_at=old),
        ]
    )
    cutoff = datetime.now() - timedelta(days=1)
    assert storage.delete(categories=["pref"], older_than=cutoff) == 1
    assert sorted(fake_mind.entries) == ["e2", "e3"]


def test_update_replaces_mind_entry(storage: MindStorage, fake_mind) -> None:
    r = rec("v1", [1, 0, 0, 0])
    storage.save([r])
    current = storage.get_record(r.id)
    storage.update(current.model_copy(update={"content": "v2"}))
    assert list(fake_mind.entries) == ["e2"]
    assert fake_mind.entries["e2"]["content"] == "v2"
    updated = storage.get_record(r.id)
    assert updated.content == "v2" and updated.metadata[MIND_ID_KEY] == "e2"


def test_reset_scope_only_drops_that_scope(storage: MindStorage, fake_mind) -> None:
    storage.save([rec("a", [1, 0, 0, 0], scope="/x"), rec("b", [0, 1, 0, 0], scope="/y")])
    storage.reset("/x")
    assert list(fake_mind.entries) == ["e2"]
    storage.reset()
    assert fake_mind.entries == {}


def test_mirror_deletes_off_keeps_mind(client: MindClient, tmp_path, fake_mind) -> None:
    s = MindStorage(client, local=str(tmp_path / "m"), mirror_deletes=False)
    r = rec("keep me", [1, 0, 0, 0])
    s.save([r])
    s.delete(record_ids=[r.id])
    s.reset()
    assert list(fake_mind.entries) == ["e1"]


def test_fail_open_keeps_local(storage: MindStorage, fake_mind, caplog) -> None:
    fake_mind.fail = True
    r = rec("offline", [1, 0, 0, 0])
    storage.save([r])
    assert storage.get_record(r.id).metadata.get(MIND_ID_KEY) is None
    assert "MIND save failed" in caplog.text


def test_fail_closed_raises(client: MindClient, tmp_path, fake_mind) -> None:
    fake_mind.fail = True
    s = MindStorage(client, local=str(tmp_path / "m"), fail_open=False)
    with pytest.raises(MindApiError):
        s.save([rec("x", [1, 0, 0, 0])])
    assert s.count() == 0


async def test_async_methods(storage: MindStorage, fake_mind) -> None:
    r = rec("async", [1, 0, 0, 0])
    await storage.asave([r])
    hits = await storage.asearch([1, 0, 0, 0])
    assert hits[0][0].id == r.id
    assert await storage.adelete(record_ids=[r.id]) == 1
    assert fake_mind.entries == {}


def test_register_factory(client: MindClient, tmp_path) -> None:
    try:
        register_mind_storage(client=client, local=str(tmp_path / "f"))
        backend = resolve_memory_storage("mind")
        assert isinstance(backend, MindStorage)
        assert resolve_memory_storage("lancedb") is None
    finally:
        set_memory_storage_factory(None)


def test_memory_uses_mind_storage(client: MindClient, tmp_path) -> None:
    from crewai.memory.unified_memory import Memory

    try:
        register_mind_storage(client=client, local=str(tmp_path / "g"))
        memory = Memory(storage="mind")
        assert isinstance(memory._storage, MindStorage)
    finally:
        set_memory_storage_factory(None)

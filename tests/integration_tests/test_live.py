"""Live smoke test against the real MIND API.

Skipped unless MIND_TEST_API_KEY is set. Use a key for a throwaway test account,
never a personal or admin key. Every MIND entry it creates is deleted at the end.

    MIND_TEST_API_KEY=mind_... pytest tests/integration_tests -m live
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator

import pytest
from crewai.memory.types import MemoryRecord

from crewai_mind import MIND_ID_KEY, MindApiError, MindClient, MindStorage, mind_tools

API_KEY = os.environ.get("MIND_TEST_API_KEY")
BASE_URL = os.environ.get("MIND_BASE_URL")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not API_KEY, reason="MIND_TEST_API_KEY not set"),
]


@pytest.fixture(scope="module")
def client() -> MindClient:
    return MindClient(api_key=API_KEY, base_url=BASE_URL)


@pytest.fixture(scope="module")
def created(client: MindClient) -> Iterator[list[str]]:
    ids: list[str] = []
    yield ids
    errors = []
    for entry_id in ids:
        try:
            client.delete_entry(entry_id)
        except MindApiError as e:
            if e.status != 404:  # already removed by the test itself
                errors.append(f"{entry_id}: {e}")
    assert not errors, f"cleanup failed: {errors}"


def _gone(client: MindClient, entry_id: str) -> bool:
    try:
        client.get_entry(entry_id)
    except MindApiError as e:
        return e.status == 404
    return False


def test_tools_round_trip(client: MindClient, created: list[str]) -> None:
    query, context, remember = mind_tools(client=client, default_tags=["crewai", "smoke-test"])
    marker = f"crewai-mind smoke {int(time.time())}"
    out = json.loads(remember.run(content=f"{marker}: the crew prefers short briefs."))
    assert out["stored"] is True and out["id"]
    created.append(out["id"])
    assert marker in client.get_entry(out["id"])["content"]

    assert isinstance(query.run(query="What does the crew prefer for briefs?"), str)
    assert isinstance(context.run(sections=["recent"], max_tokens=500), str)


def test_storage_mirrors_save_update_delete(
    client: MindClient, created: list[str], tmp_path
) -> None:
    storage = MindStorage(
        client, local=str(tmp_path / "mem"), tags=["crewai", "smoke-test"], fail_open=False
    )
    record = MemoryRecord(
        content=f"crewai-mind storage smoke {int(time.time())}",
        embedding=[1.0, 0.0, 0.0, 0.0],
        scope="/smoke",
        categories=["test"],
    )
    storage.save([record])
    first = storage.get_record(record.id).metadata[MIND_ID_KEY]
    created.append(first)
    assert client.get_entry(first)["content"] == record.content

    storage.update(storage.get_record(record.id).model_copy(update={"content": "updated"}))
    second = storage.get_record(record.id).metadata[MIND_ID_KEY]
    created.append(second)
    assert second != first and _gone(client, first)
    assert client.get_entry(second)["content"] == "updated"

    assert storage.delete(record_ids=[record.id]) == 1
    assert _gone(client, second)

from __future__ import annotations

import json

import pytest
from crewai.tools import BaseTool

from crewai_mind import (
    MindClient,
    MindContextTool,
    MindQueryTool,
    MindRememberTool,
    mind_tools,
)


def test_tools_are_crewai_base_tools(client: MindClient) -> None:
    tools = mind_tools(client=client)
    assert [t.name for t in tools] == ["mind_query", "mind_context", "mind_remember"]
    for tool in tools:
        assert isinstance(tool, BaseTool)
        assert tool.description
        assert any(v.name == "MIND_API_KEY" for v in tool.env_vars)


def test_remember_stores_entry_with_tags(client: MindClient, fake_mind) -> None:
    tool = MindRememberTool(client=client, folder="Agents/Crew")
    out = json.loads(tool.run(content="Dana prefers mornings.", tags=["prefs", "crewai"]))
    assert out == {"stored": True, "id": "e1", "title": None}
    body = fake_mind.entries["e1"]
    assert body["content"] == "Dana prefers mornings."
    assert body["tags"] == ["crewai", "prefs"]
    assert body["folder"] == "Agents/Crew"


def test_remember_rejects_empty_content(client: MindClient) -> None:
    with pytest.raises(Exception):  # noqa: B017 - crewai wraps the validation error
        MindRememberTool(client=client).run(content="")


def test_query_is_retrieve_only(client: MindClient, fake_mind) -> None:
    out = MindQueryTool(client=client).run(query="What does Dana prefer?")
    assert "ctx for What does Dana prefer?" in out
    assert "- doc A" in out
    _, path, body = fake_mind.calls[-1]
    assert path == "/developer/v1/query"
    assert body["retrieve_only"] is True
    assert body["max_context_tokens"] == 8000
    assert "mode" not in body


def test_query_passes_mode(client: MindClient, fake_mind) -> None:
    MindQueryTool(client=client).run(query="Who is Dana?", mode="local", max_context_tokens=2000)
    body = fake_mind.calls[-1][2]
    assert body["mode"] == "local" and body["max_context_tokens"] == 2000


def test_context_renders_sections(client: MindClient, fake_mind) -> None:
    out = MindContextTool(client=client).run(sections=["user", "rules"], for_task="plan a trip")
    assert out == "## USER\n- Dana [2026-12-01]"
    body = fake_mind.calls[-1][2]
    assert body == {"sections": ["user", "rules"], "for_task": "plan a trip"}


async def test_async_paths(client: MindClient, fake_mind) -> None:
    out = await MindRememberTool(client=client)._arun(content="async note", title="Note")
    assert json.loads(out)["title"] == "Note"
    assert "ctx for q" in await MindQueryTool(client=client)._arun(query="q")
    assert "Dana" in await MindContextTool(client=client)._arun()


def test_api_key_builds_client(monkeypatch) -> None:
    monkeypatch.delenv("MIND_API_KEY", raising=False)
    tool = MindQueryTool(api_key="mind_x", base_url="https://mind.test")
    assert tool.client.base_url == "https://mind.test"
    assert "mind_x" not in repr(tool.client)


def test_env_key_builds_client(monkeypatch) -> None:
    monkeypatch.setenv("MIND_API_KEY", "mind_env")
    assert MindContextTool().client.base_url == "https://m-i-n-d.ai"


def test_missing_key_raises(monkeypatch) -> None:
    monkeypatch.delenv("MIND_API_KEY", raising=False)
    with pytest.raises(ValueError, match="MIND API key"):
        MindQueryTool()


def test_mind_tools_default_tags(client: MindClient, fake_mind) -> None:
    remember = mind_tools(client=client, default_tags=["crew-a"])[2]
    remember.run(content="x")
    assert fake_mind.entries["e1"]["tags"] == ["crew-a"]

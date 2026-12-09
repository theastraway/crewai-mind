from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from crewai_mind import MindClient


class FakeMind:
    """In-memory stand-in for the MIND REST API, served through httpx.MockTransport."""

    def __init__(self) -> None:
        self.entries: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, str, Any]] = []
        self.fail = False
        self._n = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        path = request.url.path
        self.calls.append((request.method, path, body))
        assert request.headers["X-API-Key"] == "mind_test"
        if self.fail:
            return httpx.Response(503, text="down")
        if request.method == "POST" and path == "/developer/v1/entries":
            self._n += 1
            entry_id = f"e{self._n}"
            self.entries[entry_id] = body
            return httpx.Response(200, json={"entry_id": entry_id, "title": body.get("title")})
        if request.method == "DELETE" and path.startswith("/developer/v1/entries/"):
            self.entries.pop(path.rsplit("/", 1)[1], None)
            return httpx.Response(200, json={"deleted": True})
        if request.method == "POST" and path == "/developer/v1/query":
            return httpx.Response(
                200, json={"response": f"ctx for {body['query']}", "sources": ["doc A"]}
            )
        if request.method == "POST" and path == "/developer/v1/context":
            return httpx.Response(
                200,
                json={
                    "sections": [
                        {"section": "user", "items": [{"text": "Dana", "date": "2026-12-01"}]},
                        {"section": "rules", "items": []},
                    ]
                },
            )
        return httpx.Response(404, text="nope")


@pytest.fixture
def fake_mind() -> FakeMind:
    return FakeMind()


@pytest.fixture
def client(fake_mind: FakeMind) -> MindClient:
    return MindClient(
        api_key="mind_test",
        base_url="https://mind.test",
        transport=httpx.MockTransport(fake_mind.handler),
        async_transport=httpx.MockTransport(fake_mind.handler),
    )

"""Minimal client for the MIND Developer REST API (https://m-i-n-d.ai/developer).

Endpoint shapes follow the official MIND MCP server (github.com/theastraway/MIND_mcp)
and the MIND LangChain package (github.com/theastraway/langchain-mind).
"""

from __future__ import annotations

import os
from typing import Any, Literal, Mapping, Optional

import httpx

from crewai_mind._version import __version__

DEFAULT_BASE_URL = "https://m-i-n-d.ai"
DEFAULT_TIMEOUT = 60.0

QueryMode = Literal["mix", "hybrid", "global", "local", "naive"]
ContextSection = Literal["soul", "user", "rules", "priorities", "recent"]


class MindApiError(Exception):
    """Raised when the MIND API returns a non-2xx response."""

    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self.body = body
        super().__init__(f"MIND API error {status}: {body[:500]}")


def _clean(params: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    return {k: v for k, v in (params or {}).items() if v is not None and v != ""}


def _parse(res: httpx.Response) -> Any:
    text = res.text
    if res.status_code >= 400:
        raise MindApiError(res.status_code, text)
    if not text:
        return None
    try:
        return res.json()
    except ValueError:
        return text


class MindClient:
    """Sync and async client for the MIND Developer API.

    Args:
        api_key: MIND API key (starts with ``mind_``). Defaults to the
            ``MIND_API_KEY`` environment variable. Create one at
            https://m-i-n-d.ai -> Settings -> Developer -> API Keys.
        base_url: Base URL of the MIND API. Defaults to ``MIND_BASE_URL`` or
            https://m-i-n-d.ai.
        timeout: Request timeout in seconds.
        headers: Extra headers sent with every request.
        transport: Optional httpx transport (for tests and proxies).
        async_transport: Optional httpx async transport.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        headers: Optional[Mapping[str, str]] = None,
        transport: Optional[httpx.BaseTransport] = None,
        async_transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        key = api_key or os.environ.get("MIND_API_KEY")
        if not key:
            raise ValueError(
                "A MIND API key is required. Pass api_key or set MIND_API_KEY. "
                "Create one at https://m-i-n-d.ai/developer"
            )
        self.base_url = (base_url or os.environ.get("MIND_BASE_URL") or DEFAULT_BASE_URL).rstrip(
            "/"
        )
        self.timeout = timeout
        self._headers = {
            **dict(headers or {}),
            "X-API-Key": key,
            "Content-Type": "application/json",
            "User-Agent": f"crewai-mind/{__version__}",
        }
        self._transport = transport
        self._async_transport = async_transport

    def __repr__(self) -> str:  # never expose the key
        return f"MindClient(base_url={self.base_url!r})"

    # -- transport -----------------------------------------------------------
    def request(
        self,
        method: str,
        path: str,
        json: Any = None,
        params: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        """Send a request to ``{base_url}{path}`` and return the parsed JSON."""
        with httpx.Client(
            base_url=self.base_url,
            headers=self._headers,
            timeout=self.timeout,
            transport=self._transport,
            follow_redirects=True,
        ) as http:
            res = http.request(method, path, json=json, params=_clean(params))
        return _parse(res)

    async def arequest(
        self,
        method: str,
        path: str,
        json: Any = None,
        params: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        """Async version of :meth:`request`."""
        async with httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._headers,
            timeout=self.timeout,
            transport=self._async_transport,
            follow_redirects=True,
        ) as http:
            res = await http.request(method, path, json=json, params=_clean(params))
        return _parse(res)

    # -- endpoints -----------------------------------------------------------
    def query(self, query: str, **kwargs: Any) -> dict[str, Any]:
        """POST /developer/v1/query: search the knowledge graph."""
        body = {"query": query, **_clean(kwargs)}
        return self.request("POST", "/developer/v1/query", body)

    async def aquery(self, query: str, **kwargs: Any) -> dict[str, Any]:
        body = {"query": query, **_clean(kwargs)}
        return await self.arequest("POST", "/developer/v1/query", body)

    def context(self, **kwargs: Any) -> dict[str, Any]:
        """POST /developer/v1/context: dated, sourced session context."""
        return self.request("POST", "/developer/v1/context", _clean(kwargs))

    async def acontext(self, **kwargs: Any) -> dict[str, Any]:
        return await self.arequest("POST", "/developer/v1/context", _clean(kwargs))

    def create_entry(self, content: str, **kwargs: Any) -> dict[str, Any]:
        """POST /developer/v1/entries: store a private entry."""
        body = {"content": content, **_clean(kwargs)}
        return self.request("POST", "/developer/v1/entries", body)

    async def acreate_entry(self, content: str, **kwargs: Any) -> dict[str, Any]:
        body = {"content": content, **_clean(kwargs)}
        return await self.arequest("POST", "/developer/v1/entries", body)

    def delete_entry(self, entry_id: str) -> Any:
        """DELETE /developer/v1/entries/{id}."""
        return self.request("DELETE", f"/developer/v1/entries/{entry_id}")

    async def adelete_entry(self, entry_id: str) -> Any:
        return await self.arequest("DELETE", f"/developer/v1/entries/{entry_id}")

    def get_entry(self, entry_id: str) -> dict[str, Any]:
        """GET /developer/v1/entries/{id}."""
        return self.request("GET", f"/developer/v1/entries/{entry_id}")

    def list_workspaces(self) -> dict[str, Any]:
        """GET /developer/v1/workspaces."""
        return self.request("GET", "/developer/v1/workspaces")

    async def alist_workspaces(self) -> dict[str, Any]:
        return await self.arequest("GET", "/developer/v1/workspaces")

    def list_projects(self, workspace_id: str) -> dict[str, Any]:
        """GET /developer/v1/workspaces/{id}/projects."""
        return self.request("GET", f"/developer/v1/workspaces/{workspace_id}/projects")

    async def alist_projects(self, workspace_id: str) -> dict[str, Any]:
        path = f"/developer/v1/workspaces/{workspace_id}/projects"
        return await self.arequest("GET", path)

    def list_todos(self, **params: Any) -> dict[str, Any]:
        """GET /developer/v1/todos."""
        return self.request("GET", "/developer/v1/todos", params=params)

    async def alist_todos(self, **params: Any) -> dict[str, Any]:
        return await self.arequest("GET", "/developer/v1/todos", params=params)

    def create_todo(self, project_id: str, title: str, **kwargs: Any) -> dict[str, Any]:
        """POST /developer/v1/todos."""
        body = {"project_id": project_id, "title": title, **_clean(kwargs)}
        return self.request("POST", "/developer/v1/todos", body)

    async def acreate_todo(self, project_id: str, title: str, **kwargs: Any) -> dict[str, Any]:
        body = {"project_id": project_id, "title": title, **_clean(kwargs)}
        return await self.arequest("POST", "/developer/v1/todos", body)

    def delete_todo(self, todo_id: str) -> Any:
        """DELETE /developer/v1/todos/{id}."""
        return self.request("DELETE", f"/developer/v1/todos/{todo_id}")


def render_context(res: Optional[Mapping[str, Any]]) -> str:
    """Render a /developer/v1/context response as plain text for a prompt."""
    parts: list[str] = []
    for section in (res or {}).get("sections") or []:
        items = [i for i in section.get("items") or [] if i and i.get("text")]
        if not items:
            continue
        lines = [
            f"- {i['text'].strip()}" + (f" [{i['date']}]" if i.get("date") else "") for i in items
        ]
        title = str(section.get("section", "")).upper()
        parts.append(f"## {title}\n" + "\n".join(lines))
    return "\n\n".join(parts)

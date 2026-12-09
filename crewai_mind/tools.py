"""CrewAI tools that give agents MIND as their long-term memory."""

from __future__ import annotations

import json
from typing import Any, Literal, Optional

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from crewai_mind.client import MindClient, render_context

Section = Literal["soul", "user", "rules", "priorities", "recent"]
Mode = Literal["mix", "hybrid", "global", "local", "naive"]

_ENV_VARS = [
    EnvVar(
        name="MIND_API_KEY",
        description="MIND API key (starts with mind_). Create one at https://m-i-n-d.ai/developer",
        required=True,
    ),
    EnvVar(
        name="MIND_BASE_URL",
        description="MIND API base URL. Defaults to https://m-i-n-d.ai",
        required=False,
        default="https://m-i-n-d.ai",
    ),
]


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


class _MindTool(BaseTool):
    """Shared configuration for MIND tools.

    Pass ``client=MindClient(...)``, or ``api_key`` (and optionally ``base_url``);
    with neither, the ``MIND_API_KEY`` environment variable is used.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: MindClient = Field(exclude=True)
    """The MIND API client."""

    env_vars: list[EnvVar] = Field(default_factory=lambda: list(_ENV_VARS))

    @model_validator(mode="before")
    @classmethod
    def _build_client(cls, values: Any) -> Any:
        if isinstance(values, dict) and values.get("client") is None:
            values = dict(values)
            key = values.pop("api_key", None)
            if isinstance(key, SecretStr):
                key = key.get_secret_value()
            values["client"] = MindClient(api_key=key, base_url=values.pop("base_url", None))
        return values


# -- mind_remember -------------------------------------------------------------
class MindRememberInput(BaseModel):
    """Input for MindRememberTool."""

    content: str = Field(
        min_length=1,
        description="What to remember, written as a complete, self-contained note.",
    )
    title: Optional[str] = Field(default=None, description="Short plain-language title.")
    tags: Optional[list[str]] = Field(default=None, description="Optional tags.")


class MindRememberTool(_MindTool):
    """Store a private entry in MIND (what the MCP ``mind_remember`` tool does).

    Example:
        .. code-block:: python

            from crewai_mind import MindRememberTool

            tool = MindRememberTool()  # reads MIND_API_KEY
            tool.run(content="Dana prefers morning meetings.")
    """

    name: str = "mind_remember"
    description: str = (
        "Save something worth remembering to MIND, the user's long-term memory: a "
        "fact, preference, decision, or the outcome of a task. Stored as a private "
        "entry. Write a self-contained note with names and dates so it can be found later."
    )
    args_schema: type[BaseModel] = MindRememberInput

    default_tags: list[str] = Field(default_factory=lambda: ["crewai"])
    """Tags added to every entry this tool stores."""
    folder: Optional[str] = None
    """Folder (id, name or "Parent/Child" path) for entries. Omit and MIND files them."""

    def _body(self, title: Optional[str], tags: Optional[list[str]]) -> dict[str, Any]:
        merged = list(dict.fromkeys([*self.default_tags, *(tags or [])]))
        return {"title": title, "tags": merged, "folder": self.folder}

    @staticmethod
    def _out(res: Any, title: Optional[str]) -> str:
        res = res if isinstance(res, dict) else {}
        return _dump(
            {
                "stored": True,
                "id": res.get("id") or res.get("entry_id"),
                "title": res.get("title") or title,
            }
        )

    def _run(
        self,
        content: str,
        title: Optional[str] = None,
        tags: Optional[list[str]] = None,
        **_: Any,
    ) -> str:
        res = self.client.create_entry(content, **self._body(title, tags))
        return self._out(res, title)

    async def _arun(
        self,
        content: str,
        title: Optional[str] = None,
        tags: Optional[list[str]] = None,
        **_: Any,
    ) -> str:
        res = await self.client.acreate_entry(content, **self._body(title, tags))
        return self._out(res, title)


# -- mind_query ----------------------------------------------------------------
class MindQueryInput(BaseModel):
    """Input for MindQueryTool."""

    query: str = Field(min_length=1, description="A specific, full-sentence question.")
    mode: Optional[Mode] = Field(
        default=None,
        description=(
            "Search mode. Omit for the server default. naive = text passages, "
            "local = one entity, global = themes, mix = most complete."
        ),
    )
    max_context_tokens: Optional[int] = Field(
        default=None, ge=1000, le=30000, description="Ceiling on retrieved context."
    )


class MindQueryTool(_MindTool):
    """Search the MIND knowledge graph. Retrieve-only, so it spends no MIND credits.

    Example:
        .. code-block:: python

            from crewai_mind import MindQueryTool

            tool = MindQueryTool()
            tool.run(query="What does Dana prefer for meetings?")
    """

    name: str = "mind_query"
    description: str = (
        "Search MIND, the user's long-term memory and knowledge graph (people, "
        "projects, decisions, past outcomes). Call this before answering questions "
        "about the user's world. Ask a specific, full-sentence question. Returns "
        "retrieved context for you to read; an empty result means the query missed, "
        "not that the thing does not exist."
    )
    args_schema: type[BaseModel] = MindQueryInput

    default_max_context_tokens: int = 8000
    """Context ceiling used when the agent does not pass one."""

    def _body(self, mode: Optional[str], max_context_tokens: Optional[int]) -> dict[str, Any]:
        return {
            "retrieve_only": True,
            "mode": mode,
            "max_context_tokens": max_context_tokens or self.default_max_context_tokens,
        }

    @staticmethod
    def _out(res: Any) -> str:
        res = res if isinstance(res, dict) else {"response": res}
        context = res.get("response") or ""
        sources = res.get("sources") or []
        if not context:
            return "MIND returned no context for this query. Try a more specific question."
        if sources:
            context += "\n\nSources:\n" + "\n".join(f"- {s}" for s in sources)
        return str(context)

    def _run(
        self,
        query: str,
        mode: Optional[str] = None,
        max_context_tokens: Optional[int] = None,
        **_: Any,
    ) -> str:
        return self._out(self.client.query(query, **self._body(mode, max_context_tokens)))

    async def _arun(
        self,
        query: str,
        mode: Optional[str] = None,
        max_context_tokens: Optional[int] = None,
        **_: Any,
    ) -> str:
        res = await self.client.aquery(query, **self._body(mode, max_context_tokens))
        return self._out(res)


# -- mind_context --------------------------------------------------------------
class MindContextInput(BaseModel):
    """Input for MindContextTool."""

    sections: Optional[list[Section]] = Field(
        default=None, description="Sections to load. Defaults to all five."
    )
    for_task: Optional[str] = Field(
        default=None, description="One or two sentences on the task, to steer retrieval."
    )
    max_tokens: Optional[int] = Field(
        default=None, ge=200, le=50000, description="Soft size ceiling (default 6000)."
    )


class MindContextTool(_MindTool):
    """Load the user's identity, rules, priorities and recent activity from MIND.

    Example:
        .. code-block:: python

            from crewai_mind import MindContextTool

            tool = MindContextTool()
            tool.run(sections=["user", "priorities"])
    """

    name: str = "mind_context"
    description: str = (
        "Load the user's persistent context from MIND: identity, operating rules, "
        "current priorities and recent activity. Call once at the start of a task. "
        "Each item carries a date; when two items conflict, the newer one wins."
    )
    args_schema: type[BaseModel] = MindContextInput

    @staticmethod
    def _out(res: Any) -> str:
        text = render_context(res if isinstance(res, dict) else None)
        return text or "MIND returned no context."

    def _run(
        self,
        sections: Optional[list[str]] = None,
        for_task: Optional[str] = None,
        max_tokens: Optional[int] = None,
        **_: Any,
    ) -> str:
        res = self.client.context(sections=sections, for_task=for_task, max_tokens=max_tokens)
        return self._out(res)

    async def _arun(
        self,
        sections: Optional[list[str]] = None,
        for_task: Optional[str] = None,
        max_tokens: Optional[int] = None,
        **_: Any,
    ) -> str:
        res = await self.client.acontext(
            sections=sections, for_task=for_task, max_tokens=max_tokens
        )
        return self._out(res)


def mind_tools(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    *,
    client: Optional[MindClient] = None,
    default_tags: Optional[list[str]] = None,
    folder: Optional[str] = None,
) -> list[BaseTool]:
    """Return the three MIND tools sharing one client, ready for ``Agent(tools=...)``."""
    shared = client or MindClient(api_key=api_key, base_url=base_url)
    remember = MindRememberTool(client=shared, folder=folder)
    if default_tags is not None:
        remember.default_tags = list(default_tags)
    return [MindQueryTool(client=shared), MindContextTool(client=shared), remember]

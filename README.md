# crewai-mind

[![CI](https://github.com/theastraway/crewai-mind/actions/workflows/ci.yml/badge.svg)](https://github.com/theastraway/crewai-mind/actions/workflows/ci.yml)

Long-term memory for [CrewAI](https://github.com/crewAIInc/crewAI) crews, backed by
[MIND](https://m-i-n-d.ai), a persistent memory and knowledge graph for AI agents.

What a crew learns in MIND is also there for every other agent and app connected to the same
MIND account, such as Claude, Cursor or an n8n workflow. The reverse is true too.

The package has two parts:

- **Agent tools.** `mind_query`, `mind_context` and `mind_remember` are CrewAI `BaseTool`s.
  Agents use them to read from and write to the MIND knowledge graph.
- **A memory storage backend.** `MindStorage` plugs into CrewAI's unified `Memory` through its
  `StorageBackend` interface. Every memory the crew saves is also stored in MIND as a private
  entry.

## Install

```bash
pip install crewai-mind
```

It needs `crewai>=1.15` and Python 3.10 to 3.13. You also need a MIND API key, which starts with
`mind_`. Create one at [m-i-n-d.ai/developer](https://m-i-n-d.ai/developer)
(Settings → Developer → API Keys).

```bash
export MIND_API_KEY=mind_...
```

## Agent tools

```python
from crewai import Agent, Crew, Task
from crewai_mind import mind_tools

researcher = Agent(
    role="Account researcher",
    goal="Brief the team on a customer using what we already know",
    backstory="You check MIND before you answer and record what you learn.",
    tools=mind_tools(),  # mind_query, mind_context, mind_remember
)

task = Task(
    description="What do we know about Dana's renewal? Save any new decision to MIND.",
    expected_output="A short brief",
    agent=researcher,
)

Crew(agents=[researcher], tasks=[task]).kickoff()
```

| Tool | What it does | MIND endpoint |
| --- | --- | --- |
| `MindQueryTool` (`mind_query`) | Searches the knowledge graph and returns the retrieved context. It is retrieve-only, so it uses no MIND credits. | `POST /developer/v1/query` |
| `MindContextTool` (`mind_context`) | Loads the user's identity, rules, priorities and recent activity. | `POST /developer/v1/context` |
| `MindRememberTool` (`mind_remember`) | Stores a private entry. | `POST /developer/v1/entries` |

Every tool accepts `client=MindClient(...)`, or `api_key=` and `base_url=`. With none of them,
it reads the `MIND_API_KEY` environment variable. `MindRememberTool` also accepts `default_tags`
and a `folder`.

## Crew memory in MIND

CrewAI's `Memory` searches its storage by embedding. `MindStorage` keeps a local CrewAI vector
store (LanceDB by default) that answers those searches. It writes through to MIND:

- **Save.** Each record becomes a private MIND entry, with your tags, the record's categories
  and its scope as tags.
- **Update.** The MIND entry is replaced.
- **Delete and reset.** The matching MIND entries are removed. Pass `mirror_deletes=False` to keep
  them in MIND.

```python
from crewai import Crew
from crewai.memory.unified_memory import Memory
from crewai_mind import MindStorage

memory = Memory(storage=MindStorage(tags=["crewai", "sales-crew"]))
crew = Crew(agents=[...], tasks=[...], memory=memory)
```

You can also register it once and use the spec string:

```python
from crewai_mind import register_mind_storage

register_mind_storage(local="./.crew_memory")  # kwargs go to MindStorage
memory = Memory(storage="mind")
```

| `MindStorage` option | Default | What it does |
| --- | --- | --- |
| `client` / `api_key` / `base_url` | `MIND_API_KEY` env | How to reach MIND. |
| `local` | CrewAI's LanceDB path | The local vector backend. Pass a path, or any CrewAI `StorageBackend`. |
| `tags` | `["crewai"]` | Tags added to every MIND entry. |
| `folder` | MIND files it | The MIND folder for entries, as an id, a name or a `Parent/Child` path. |
| `mirror_deletes` | `True` | Whether to remove MIND entries when the crew deletes, updates or resets memories. |
| `fail_open` | `True` | If MIND is unreachable, log a warning and keep the crew running on local memory. Set `False` to raise instead. |

Agents can then use `mind_query` to find what the crew remembered, from inside the crew or from
any other MIND-connected tool.

## Development

```bash
uv sync --group test --group lint
uv run ruff check . && uv run ruff format --check .
uv run pytest tests/unit_tests --disable-socket --allow-unix-socket
MIND_TEST_API_KEY=mind_... uv run pytest tests/integration_tests -v   # live API
```

## License

MIT. MIND is built by Astra AI. Related packages:
[langchain-mind](https://github.com/theastraway/langchain-mind),
[llama-index-memory-mind](https://github.com/theastraway/llama-index-memory-mind) and the
[MIND MCP server](https://github.com/theastraway/MIND_mcp).

## Release

Releases are published to PyPI from a maintainer's machine, not from GitHub Actions (Actions is turned off on theastraway repos).

1. Bump the version and merge to `main`.
2. Run `~/.claude/scripts/pypi-publish-all.sh crewai-mind` on the release Mac. It builds the sdist and wheel, runs `twine check --strict`, uploads with an account-scoped PyPI API token, and confirms the new version on PyPI. A version already on PyPI is skipped.

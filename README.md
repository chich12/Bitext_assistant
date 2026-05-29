# Customer-service analyst agent — scaffold

This repo is a **minimal starting point** for a LangGraph **ReAct** agent. Implement routing, tools, memory, and MCP step by step per your assignment brief.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
# Fill in Nebius Token Factory OPENAI_* values
```

Runtime deps are duplicated in **`pyproject.toml`** and **`requirements.txt`** (assignment-friendly).

## Run

```bash
python main.py
# Optional: richer logs (`chat_model_*` payloads are truncated unless DEBUG).
LOG_LEVEL=DEBUG python main.py
```

### Streamlit UI

LLM credentials still come from `.env`. The sidebar only controls conversation identity (`Session ID` and `User ID`).

```bash
streamlit run streamlit_app.py
```

Structured logging includes **router rationale**, **`tool_start` / `tool_end`**, summarized **chat model inputs**, and per-step **`AIMessage.tool_calls`** (see `src/cs_agent/callbacks.py`). For streamed lifecycle events instead of callbacks, LangGraph exposes **`CompiledGraph.astream_events()`** (“events API”).

## MCP Server

The FastMCP server exposes safe dataset tools only. It does not expose raw SQL.

Start the server with stdio transport:

```bash
python -m cs_agent.mcp_server
```

Available MCP tools:

- `count_rows(category=None, intent=None)` — count examples, optionally filtered.
- `list_categories()` — list dataset categories.
- `list_intents(category=None)` — list intents, optionally scoped to a category.
- `show_examples(n=5, category=None, intent=None)` — show up to 10 labelled examples.

### MCP client smoke test

The repo includes a real MCP client smoke test in `tests/test_mcp_client.py`.
It starts the server over stdio, lists the exposed tools, and calls `count_rows`.

Run the client test:

```bash
python -m pytest tests/test_mcp_client.py -q
```

The test uses `session.call_tool("count_rows", {"category": "REFUND"})`
and verifies the response contains `"count": 2992`.

## Layout

- `src/cs_agent/config.py` — environment variables
- `src/cs_agent/router.py` — `RouterDecision` + router system prompt
- `src/cs_agent/bitext_data.py` — Hugging Face `datasets` loader (cached)
- `src/cs_agent/tools.py` — Bitext analysis tools (`TOOLS`)
- `src/cs_agent/mcp_server.py` — FastMCP dataset server
- `src/cs_agent/callbacks.py` — structured logging helpers + AIMessage introspection (`BitextReactLoggingCallback`)
- `src/cs_agent/agent.py` — LangGraph: `router` → `decline` | `react`
- `main.py` — interactive CLI
- `streamlit_app.py` — Streamlit chat UI

Also: **`requirements.txt`** (semver ranges matching `pyproject.toml`).

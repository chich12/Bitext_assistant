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

Structured logging includes **router rationale**, **`tool_start` / `tool_end`**, summarized **chat model inputs**, and per-step **`AIMessage.tool_calls`** (see `src/cs_agent/callbacks.py`). For streamed lifecycle events instead of callbacks, LangGraph exposes **`CompiledGraph.astream_events()`** (“events API”).

## Layout

- `src/cs_agent/config.py` — environment variables
- `src/cs_agent/router.py` — `RouterDecision` + router system prompt
- `src/cs_agent/bitext_data.py` — Hugging Face `datasets` loader (cached)
- `src/cs_agent/tools.py` — Bitext analysis tools (`TOOLS`)
- `src/cs_agent/callbacks.py` — structured logging helpers + AIMessage introspection (`BitextReactLoggingCallback`)
- `src/cs_agent/agent.py` — LangGraph: `router` → `decline` | `react`
- `main.py` — interactive CLI

Also: **`requirements.txt`** (semver ranges matching `pyproject.toml`).

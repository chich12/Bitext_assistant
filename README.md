# Customer-service analyst agent — scaffold

This repo is a **minimal starting point** for a LangGraph **ReAct** agent. Implement routing, tools, memory, and MCP step by step per your assignment brief.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
# Fill in Nebius Token Factory OPENAI_* values
```

## Run

```bash
python main.py
```

**Current iteration:** router → `create_react_agent` with an **empty tool list** (no grounded dataset calls yet; model is instructed not to invent numbers).

## Layout

- `src/cs_agent/config.py` — environment variables
- `src/cs_agent/router.py` — `RouterDecision` + router system prompt
- `src/cs_agent/graph.py` — LangGraph: `router` → `decline` | `react` (`create_react_agent`, no tools)
- `src/cs_agent/tools.py` — tool stubs (not used yet)
- `main.py` — interactive CLI

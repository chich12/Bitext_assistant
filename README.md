# Customer-Service Data Analyst Agent — Bitext

A LangGraph **ReAct** agent that answers questions about the
[Bitext customer-service dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset):
structured queries (counts, distributions, examples), open-ended summaries, and
graceful declines for out-of-scope questions. It has persistent conversation
memory, a user profile, and exposes dataset tools over an MCP server.

> Author: **Michael Tsitrin**

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
# Fill in your Nebius Token Factory OPENAI_* values (see below)
```

`.env` needs three values:

```
OPENAI_API_KEY=...                                  # Nebius Token Factory key
OPENAI_BASE_URL=https://api.tokenfactory.nebius.com/v1/
OPENAI_MODEL=meta-llama/Llama-3.3-70B-Instruct
```

The Bitext dataset is downloaded automatically from Hugging Face on first run
and cached in an in-memory SQLite table.

## Run the CLI

```bash
python main.py                      # session "default"
python main.py --session my_session # named, resumable session
```

The CLI drops into an interactive loop and prints each turn's **reasoning
trail** (router decision, tool calls, and observations) alongside the final
answer. Raise verbosity with `LOG_LEVEL=DEBUG python main.py`.

Conversation state is checkpointed to `checkpoints.db`, so reusing the same
`--session` ID after a restart restores the full conversation.

Example questions:

- "What categories exist in the dataset?"
- "How many refund requests did we get?"
- "Show me 5 examples of the SHIPPING category."
- "Summarize how agents respond to complaint intents."
- "Who is the president of France?" → politely declined (out of scope)

## Architecture

**Model.** One Nebius Token Factory model, `meta-llama/Llama-3.3-70B-Instruct`,
is used for every LLM call (router, ReAct agent, profile extraction). It's an
open, strong instruction-following model with reliable tool-calling, which the
agent depends on for both routing and SQL generation. The router and profile
extractor use structured output (Pydantic), so a single capable model keeps the
setup simple while staying accurate; temperature is 0 for deterministic
classification and grounded answers.

**Graph** (`src/cs_agent/agent.py`):

```
START → init_profile → router ─┬─ decline → END      (out-of-scope)
                               └─ react → profile → END
```

- **init_profile** — loads the user profile facts from `context.md` into state.
- **router** — classifies the turn as `structured`, `unstructured`, or
  `out_of_scope` (Pydantic `RouterDecision`), using recent history so follow-ups
  like "show 3 more" stay in scope. Out-of-scope turns are declined without
  answering from general knowledge.
- **react** — a `create_agent` ReAct loop with a `recursion_limit` of
  `MAX_AGENT_ITERATIONS` (12). If it hits the limit it returns a graceful
  fallback message instead of looping forever.
- **profile** — distills durable facts about the user (name, interests,
  preferences) and persists them to `context.md`.

**Tool.** The agent has one tool, **`query_dataset`** (`src/cs_agent/tools.py`):
a read-only `SELECT` over the `bitext` SQLite table, guarded by a SELECT-only
regex and a 200-row cap. Its Pydantic schema description documents the columns,
the valid category/intent pairs, and copy-paste SQL patterns — one
well-described tool the model can drive for counts, distributions, filtering,
sampling, and substring search. (Multi-step reasoning falls out of this: e.g.
"how many refund requests?" → inspect intents → grounded `COUNT`.)

**Memory.**

- *Conversation (episodic)* — LangGraph `SqliteSaver` checkpoints keyed by
  session ID, persisted to `checkpoints.db` across restarts.
- *User profile* — distilled facts in `context.md`, updated each turn and
  injected into the agent's system prompt; answers "what do you remember about
  me?".

## MCP Server

The FastMCP server (`src/cs_agent/mcp_server.py`) exposes safe, parameterized
dataset tools — no raw SQL. Start it over stdio:

```bash
python -m cs_agent.mcp_server
```

Available MCP tools:

- `count_rows(category=None, intent=None)` — count examples, optionally filtered.
- `list_categories()` — list dataset categories.
- `list_intents(category=None)` — list intents, optionally scoped to a category.
- `show_examples(n=5, category=None, intent=None)` — up to 10 labelled examples.

### Connect a client

The repo includes a real stdio MCP client smoke test in
`tests/test_mcp_client.py`. It starts the server, lists the tools, and calls one:

```python
session.call_tool("count_rows", {"category": "REFUND"})
# -> {"category": "REFUND", "intent": None, "count": 2992}
```

Run it:

```bash
python -m pytest tests/test_mcp_client.py -q
```

## Streamlit UI (bonus)

```bash
streamlit run streamlit_app.py
```

LLM credentials come from `.env`. The sidebar has a **Session ID** to switch or
resume conversations. Each assistant turn shows its **reasoning steps** (tool
calls and results) in an expander, plus the final answer.

## Tests

```bash
python -m pytest -q                      # all tests
python -m pytest -m "not integration" -q # deterministic only (no LLM needed)
```

Integration tests (`-m integration`) require the `OPENAI_*` env and run the full
agent against the eight assignment example queries.

## Layout

- `src/cs_agent/config.py` — environment variables, max-iteration limit
- `src/cs_agent/router.py` — `RouterDecision` + router system prompt
- `src/cs_agent/bitext_data.py` — Hugging Face loader → cached SQLite
- `src/cs_agent/tools.py` — `query_dataset` tool (`TOOLS`)
- `src/cs_agent/profile.py` — user-profile extraction and persistence
- `src/cs_agent/mcp_server.py` — FastMCP dataset server
- `src/cs_agent/callbacks.py` — tool-call logging
- `src/cs_agent/agent.py` — LangGraph graph + ReAct node
- `main.py` — interactive CLI
- `streamlit_app.py` — Streamlit chat UI

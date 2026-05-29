"""Streamlit chat UI for the Bitext LangGraph analyst agent."""

from __future__ import annotations

import json
import logging
import os

import streamlit as st
from langchain_core.messages import HumanMessage

from cs_agent.agent import build_app
from cs_agent.bitext_data import get_sqlite_conn


def _configure_logging() -> None:
    level_name = os.environ.get("LOG_LEVEL", "WARNING").upper()
    logging.basicConfig(
        level=getattr(logging, level_name, logging.WARNING),
        format="%(levelname)s %(name)s %(message)s",
    )
    for noisy in ("httpx", "httpcore", "openai", "langchain", "datasets", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(
            max(getattr(logging, level_name, logging.WARNING), logging.WARNING)
        )


@st.cache_resource(show_spinner="Loading dataset and agent…")
def _load_agent():
    get_sqlite_conn()
    return build_app()


def _extract_ai_text(message) -> str:
    if message.type != "ai":
        return ""
    text = message.content if isinstance(message.content, str) else str(message.content)
    return text.strip()


def _summarize_steps(messages) -> list[dict]:
    """Turn new graph messages into a flat list of tool calls and results."""
    steps: list[dict] = []
    for message in messages:
        if message.type == "ai" and getattr(message, "tool_calls", None):
            for call in message.tool_calls:
                steps.append({"kind": "call", "name": call["name"], "args": call.get("args", {})})
        elif message.type == "tool":
            content = message.content if isinstance(message.content, str) else str(message.content)
            steps.append({"kind": "result", "name": getattr(message, "name", "tool"), "content": content})
    return steps


def _render_steps(steps: list[dict]) -> None:
    if not steps:
        return
    with st.expander(f"🛠️ Reasoning steps ({len(steps)})"):
        for step in steps:
            if step["kind"] == "call":
                st.markdown(f"**Tool call** `{step['name']}`")
                st.code(json.dumps(step["args"], indent=2, ensure_ascii=False), language="json")
            else:
                st.markdown(f"**Result** `{step['name']}`")
                st.code(step["content"][:2000], language="json")


_configure_logging()

st.set_page_config(page_title="Bitext Analyst", page_icon="🤖", layout="wide")
st.title("🤖 LangGraph Agent Chat")

st.session_state.setdefault("messages", [])
st.session_state.setdefault("session_id", "")

with st.sidebar:
    st.header("Configuration")
    st.caption("LLM credentials are loaded from `.env` (`OPENAI_*` variables).")
    session_id = st.text_input(
        "Session ID",
        value=st.session_state.session_id,
        placeholder="e.g. session-123",
        key="session_id",
    )

    ready = bool(session_id.strip())
    if ready:
        st.success("Ready to chat!", icon="✅")
    else:
        st.warning("Please enter a Session ID above.", icon="⚠️")

try:
    app = _load_agent()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("steps"):
            _render_steps(msg["steps"])
        st.markdown(msg["content"])

if prompt := st.chat_input("Type your message..."):
    if not ready:
        st.warning("Please set a Session ID in the sidebar first.", icon="⚠️")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        invoke_config = {"configurable": {"thread_id": session_id.strip()}}

        prior_state = app.get_state(invoke_config)
        prior_count = len(prior_state.values.get("messages", [])) if prior_state.values else 0

        with st.spinner("Thinking..."):
            out = app.invoke(
                {"messages": [HumanMessage(content=prompt)]},
                config=invoke_config,
            )

        new_messages = out["messages"][prior_count:]
        steps = _summarize_steps(new_messages)

        assistant_reply = ""
        for message in new_messages:
            text = _extract_ai_text(message)
            if text:
                assistant_reply = text
        if not assistant_reply:
            assistant_reply = "Sorry, I couldn't produce a response. Please try again."

        with st.chat_message("assistant"):
            _render_steps(steps)
            st.markdown(assistant_reply)
        st.session_state.messages.append(
            {"role": "assistant", "content": assistant_reply, "steps": steps}
        )

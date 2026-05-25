"""Shared helpers for agent integration tests."""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage


def invoke_question(app, question: str) -> dict:
    """Run one user turn through the compiled LangGraph app."""
    return app.invoke({"messages": [HumanMessage(content=question)]})


def last_ai_text(messages: list[BaseMessage]) -> str:
    """Return the final assistant message text."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            content = message.content
            if isinstance(content, str):
                return content.strip()
            return str(content).strip()
    return ""


def tool_names_used(messages: list[BaseMessage]) -> list[str]:
    """Collect tool names invoked during the run (in order)."""
    names: list[str] = []
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                name = call.get("name")
                if name:
                    names.append(name)
        elif isinstance(message, ToolMessage) and message.name:
            names.append(message.name)
    return names


def normalize(text: str) -> str:
    return text.casefold()

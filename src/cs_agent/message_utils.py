"""Utilities for extracting normalized text from chat messages."""

from __future__ import annotations

from typing import Sequence

from langchain_core.messages import BaseMessage, HumanMessage


def message_text(message: BaseMessage) -> str:
    """Return normalized text content for a chat message."""
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts).strip()
    return str(content).strip()


def last_human_text(messages: Sequence[BaseMessage]) -> str:
    """Return normalized text from the latest HumanMessage."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message_text(message)
    return ""


def last_turn_messages(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Slice messages from the most recent HumanMessage onwards."""
    for i, message in reversed(list(enumerate(messages))):
        if isinstance(message, HumanMessage):
            return list(messages[i:])
    return list(messages[-2:]) if len(messages) >= 2 else list(messages)

"""Callbacks for Bitext analyst runs — logs tool calls only."""

from __future__ import annotations

import json
import logging
from typing import Any
from uuid import UUID

from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage

_LOG = logging.getLogger(__name__)

_SNIP = 400


def _truncate(text: str, max_chars: int = _SNIP) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]} … [+{len(text) - max_chars} chars]"


class BitextReactLoggingCallback(BaseCallbackHandler):
    """Log only tool invocations (name + input) and tool errors."""

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = serialized.get("name") or "tool"
        payload = json.dumps(inputs, ensure_ascii=False, default=str) if inputs else input_str
        _LOG.info("tool_call tool=%s input=%s", name, _truncate(payload))

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        _LOG.error("tool_error: %s", error)


def log_ai_messages_tool_calls(
    messages: list[BaseMessage],
    *,
    phase: str = "react_agent",
) -> None:
    """Log tool_calls from AIMessages (post-invoke summary)."""
    for msg in messages:
        if not isinstance(msg, AIMessage) or not msg.tool_calls:
            continue
        for tc in msg.tool_calls:
            _LOG.info("%s tool_call name=%s args=%s", phase, tc["name"], _truncate(str(tc.get("args", {}))))

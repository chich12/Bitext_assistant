"""Callbacks for Bitext analyst runs.

Use :class:`BitextReactLoggingCallback` via ``invoke(..., config={"callbacks": [...]})`` so every
LangChain Runnable (including nested ``create_agent`` graphs) can emit unified logs.

**Events API:** Runnables also support ``Runnable.astream_events()`` / LangGraph ``.astream_events()``
(or ``compile().astream(..., subgraphs=True)``), which yields structured lifecycle payloads
(for example ``on_chat_model_start``, tool runs) instead of—or in addition to—subclassing
``BaseCallbackHandler``. Callbacks attach to synchronous ``invoke()`` without changing loop code.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any
from uuid import UUID

from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult

if TYPE_CHECKING:
    from collections.abc import Sequence


_LOG = logging.getLogger(__name__)

_DEF_TOOL_SNIP = 2_048
_DEF_MODEL_SNIP = 4_096


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]} … [truncated {omitted} chars]"


class BitextReactLoggingCallback(BaseCallbackHandler):
    """Log chat model turns (summary), tool I/O (truncated), and tool errors."""

    def __init__(
        self,
        *,
        tool_output_max_chars: int = _DEF_TOOL_SNIP,
        model_message_summary_max_chars: int = _DEF_MODEL_SNIP,
    ) -> None:
        self._tool_cap = tool_output_max_chars
        self._model_cap = model_message_summary_max_chars

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        parts: list[str] = []
        total_chars = 0
        batches = messages or []
        for batch_idx, batch in enumerate(batches):
            for mi, msg in enumerate(batch):
                body = getattr(msg, "content", "")
                summary = json.dumps(body) if isinstance(body, (dict, list)) else str(body or "")
                total_chars += len(summary)
                clipped = _truncate_text(summary, self._model_cap)
                parts.append(f"b{batch_idx}#{mi}:{msg.__class__.__name__}:{clipped}")

        slug = serialized.get("id") or serialized.get("name") or repr(serialized.get("repr", "?"))
        _LOG.info(
            "chat_model_start run_id=%s model=%s message_batches=%s total_chars_est=%s",
            run_id,
            slug,
            len(batches),
            total_chars,
        )
        for line in parts:
            _LOG.debug("chat_model.msg %s", line)

        return None

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        for batch in response.generations:
            for gen in batch:
                if not isinstance(gen, ChatGeneration):
                    continue
                msg = gen.message
                tool_calls = getattr(msg, "tool_calls", []) or []
                invalid = getattr(msg, "invalid_tool_calls", []) or []
                content = str(getattr(msg, "content", "") or "")
                if tool_calls:
                    _LOG.info(
                        "llm_end run_id=%s reasoning=%s tool_calls=%s",
                        run_id,
                        _truncate_text(content, self._model_cap),
                        tool_calls,
                    )
                    if invalid:
                        _LOG.warning("llm_end run_id=%s invalid_tool_calls=%s", run_id, invalid)
                else:
                    _LOG.info(
                        "llm_end run_id=%s final_answer=%s",
                        run_id,
                        _truncate_text(content, self._model_cap),
                    )
        return None

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        name = serialized.get("name") or serialized.get("id") or "tool"
        if inputs:
            payload = json.dumps(inputs, ensure_ascii=False, default=str)
        elif input_str:
            payload = input_str
        else:
            payload = "{}"

        _LOG.info(
            "tool_start run_id=%s tool=%s input=%s",
            run_id,
            name,
            _truncate_text(payload, self._tool_cap),
        )
        return None

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        rendered = json.dumps(output, ensure_ascii=False, default=str)
        _LOG.info(
            "tool_end run_id=%s output=%s",
            run_id,
            _truncate_text(rendered, self._tool_cap),
        )
        return None

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        _LOG.error("tool_error run_id=%s: %s", run_id, error)
        return None


def log_ai_messages_tool_calls(
    messages: Sequence[BaseMessage],
    *,
    phase: str = "react_agent",
    content_preview_max_chars: int = _DEF_MODEL_SNIP,
) -> None:
    """Log each AIMessage ``tool_calls`` / ``invalid_tool_calls``."""

    ai_idx = 0
    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        preview = _truncate_text(str(msg.content or ""), content_preview_max_chars)
        _LOG.info(
            "%s AIMessage[%s] tool_calls=%s invalid_tool_calls=%s content_preview=%s",
            phase,
            ai_idx,
            msg.tool_calls or [],
            msg.invalid_tool_calls or [],
            preview,
        )
        ai_idx += 1

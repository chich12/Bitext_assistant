"""Persist integration-test transcripts for manual review."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage


def _message_payload(message: BaseMessage) -> dict[str, Any]:
    payload: dict[str, Any] = {"type": type(message).__name__}
    content = getattr(message, "content", "")
    if isinstance(content, str):
        payload["content"] = content
    else:
        payload["content"] = content

    if isinstance(message, AIMessage):
        payload["tool_calls"] = message.tool_calls or []
        payload["invalid_tool_calls"] = message.invalid_tool_calls or []
    if isinstance(message, ToolMessage):
        payload["name"] = message.name
        payload["tool_call_id"] = message.tool_call_id
    return payload


def serialize_transcript(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Convert LangChain messages to JSON-serializable dicts."""
    return [_message_payload(message) for message in messages]


class QueryReportWriter:
    """Write one JSON file per query case plus a session summary."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._entries: dict[str, dict[str, Any]] = {}
        self.started_at = datetime.now(timezone.utc)

    @property
    def path(self) -> Path:
        return self.root

    def record(
        self,
        *,
        case_id: str,
        question: str,
        purpose: str,
        route: str | None,
        final_response: str,
        tools_used: list[str],
        messages: list[BaseMessage],
    ) -> Path:
        """Save a case report before assertions run."""
        entry = {
            "case_id": case_id,
            "question": question,
            "purpose": purpose,
            "route": route,
            "final_response": final_response,
            "tools_used": tools_used,
            "transcript": serialize_transcript(messages),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "outcome": None,
            "failure": None,
        }
        self._entries[case_id] = entry
        case_path = self.root / f"{case_id}.json"
        case_path.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        return case_path

    def set_outcome(self, case_id: str, outcome: str, failure: str | None = None) -> None:
        entry = self._entries.get(case_id)
        if entry is None:
            return
        entry["outcome"] = outcome
        entry["failure"] = failure
        case_path = self.root / f"{case_id}.json"
        case_path.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")

    def finalize(self) -> None:
        """Write combined JSON + Markdown summaries after the test session."""
        finished_at = datetime.now(timezone.utc)
        ordered = [self._entries[key] for key in sorted(self._entries)]

        summary = {
            "started_at": self.started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "report_dir": str(self.root),
            "cases": ordered,
        }
        (self.root / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (self.root / "summary.md").write_text(_render_markdown(summary), encoding="utf-8")


def _render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Agent query test report",
        "",
        f"- **Started:** {summary['started_at']}",
        f"- **Finished:** {summary['finished_at']}",
        f"- **Report dir:** `{summary['report_dir']}`",
        "",
        "## Overview",
        "",
        "| Case | Outcome | Route | Tools | Question |",
        "| --- | --- | --- | --- | --- |",
    ]

    for case in summary["cases"]:
        tools = ", ".join(case.get("tools_used") or []) or "—"
        outcome = case.get("outcome") or "—"
        route = case.get("route") or "—"
        question = case["question"].replace("|", "\\|")
        lines.append(
            f"| `{case['case_id']}` | {outcome} | {route} | {tools} | {question} |"
        )

    for case in summary["cases"]:
        lines.extend(
            [
                "",
                f"## {case['case_id']}",
                "",
                f"**Question:** {case['question']}",
                "",
                f"**Purpose:** {case.get('purpose') or '—'}",
                "",
                f"**Route:** `{case.get('route') or '—'}`",
                "",
                f"**Outcome:** {case.get('outcome') or '—'}",
                "",
            ]
        )
        if case.get("failure"):
            lines.extend(["**Failure:**", "", f"```text", case["failure"], "```", ""])

        lines.extend(
            [
                "**Tools used:** "
                + (", ".join(f"`{name}`" for name in case.get("tools_used") or []) or "none"),
                "",
                "**Final response:**",
                "",
                case.get("final_response") or "_(empty)_",
                "",
                f"Full transcript: `{case['case_id']}.json`",
                "",
            ]
        )

    return "\n".join(lines)


def case_from_test_item(item: Any) -> Any | None:
    """Extract the parametrized QueryCase from a pytest item, if present."""
    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return None
    if "case" not in callspec.params:
        return None
    return callspec.params["case"]


def case_id_from_item(item: Any) -> str | None:
    case = case_from_test_item(item)
    if case is None:
        return None
    return getattr(case, "id", None)

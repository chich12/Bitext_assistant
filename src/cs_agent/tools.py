"""LangChain tools over the Bitext customer-service dataset."""

from __future__ import annotations

import json
from typing import Any, Callable

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from cs_agent.bitext_data import load_bitext_train

ROW_KEYS = ("instruction", "response", "category", "intent")

# Rename dataset columns to friendlier names in tool output.
_KEY_RENAMES: dict[str, str] = {"instruction": "request"}


def _take_filtered(predicate: Callable[[dict[str, Any]], bool], limit: int) -> list[dict[str, Any]]:
    """Scan the train split in order and return up to `limit` rows matching `predicate`."""

    ds = load_bitext_train()
    rows: list[dict[str, Any]] = []
    for i in range(len(ds)):
        row = ds[i]
        if predicate(row):
            rows.append(
                {_KEY_RENAMES.get(key, key): row[key] for key in ROW_KEYS}
            )
            if len(rows) >= limit:
                break
    return rows


def _rows_payload(rows: list[dict[str, Any]], *, not_found_hint: str) -> str:
    if not rows:
        return json.dumps({"matches": [], "message": not_found_hint}, ensure_ascii=False)
    return json.dumps({"matches": len(rows), "rows": rows}, ensure_ascii=False, indent=2)


class FetchIntentArgs(BaseModel):
    intent: str = Field(
        ...,
        description=(
            "Bitext intent label, e.g. track_refund, get_refund, complaint, delivery_options. "
            "Matching is case-insensitive."
        ),
    )
    limit: int = Field(
        1,
        ge=1,
        le=500,
        description=(
            "Max rows to return. "
            "Set to 1 when the user asks for 'an example' or 'a sample'; "
            "use 3–5 for 'a few examples'; "
            "increase only if the user explicitly requests more."
        ),
    )


@tool("fetch_intent", args_schema=FetchIntentArgs)
def fetch_intent(intent: str, limit: int = 1) -> str:
    """Load rows whose `intent` matches the slug (ground truth from HF).

    Use when the user asks for examples, verbatim patterns, or text tied to one intent label.
    For aggregate counts across the full dataset, combine with other tools or ask for more rows.
    """

    needle = intent.strip().lower()

    def pred(row: dict[str, Any]) -> bool:
        return str(row["intent"]).strip().lower() == needle

    rows = _take_filtered(pred, limit)
    return _rows_payload(rows, not_found_hint=f"No rows found for intent {intent!r}.")


class FetchCategoryArgs(BaseModel):
    category: str = Field(
        ...,
        description=(
            "Bitext high-level category, e.g. REFUND, FEEDBACK, ACCOUNT, ORDER. "
            "Matching is case-insensitive."
        ),
    )
    limit: int = Field(
        1,
        ge=1,
        le=500,
        description=(
            "Max rows to return. "
            "Set to 1 when the user asks for 'an example' or 'a sample'; "
            "use 3–5 for 'a few examples'; "
            "increase only if the user explicitly requests more."
        ),
    )


@tool("fetch_category", args_schema=FetchCategoryArgs)
def fetch_category(category: str, limit: int = 1) -> str:
    """Load rows whose `category` matches (e.g. all REFUND intents grouped under REFUND).

    Use for broad exploration, sampling, or summarizing themes within a category.
    """

    needle = category.strip().upper()

    def pred(row: dict[str, Any]) -> bool:
        return str(row["category"]).strip().upper() == needle

    rows = _take_filtered(pred, limit)
    return _rows_payload(rows, not_found_hint=f"No rows found for category {category!r}.")


TOOLS: list[Any] = [fetch_intent, fetch_category]

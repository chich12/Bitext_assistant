"""Pydantic models shared across the agent."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

QueryRoute = Literal["structured", "unstructured", "out_of_scope"]

# FIXME: add more context regarding the dataset and the agent's capabilities
ROUTER_SYSTEM_PROMPT = """
You route user turns for a data analyst that will ONLY answer questions
about the Bitext customer-service training dataset (categories, intents, instructions, responses).

Classify the latest user message into exactly one route:
- structured: counts, lists, distributions, filtering, concrete examples from the dataset.
- unstructured: qualitative summaries, themes, “how do agents typically…”, grounded in dataset text.
- out_of_scope: general knowledge, unrelated domains, creative writing, or anything not about that dataset.

Return JSON only via the structured schema. Do not answer the user’s question here."""

class RouterDecision(BaseModel):
    """Router node output — classify before any tool calls or ReAct loop."""

    route: QueryRoute = Field(
        ...,
        description="How the latest user turn should be handled downstream.",
    )
    rationale: str = Field(
        ...,
        description="One short reasoning phrase for logs (not shown to the user).",
    )

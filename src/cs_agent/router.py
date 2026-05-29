"""Query router: decision schema and system prompt."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

QueryRoute = Literal["structured", "unstructured", "out_of_scope"]

ROUTER_SYSTEM_PROMPT = """
You route user turns for a data analyst that will answer questions about:
- the Bitext customer-service training dataset (categories, intents, instructions, responses)
- the user profile / conversation memory maintained by this app.

You will be given the recent conversation history followed by the latest user message.
Use the full context to classify the turn -- short follow-ups like "give me 3 more",
"show more", "what about X?", or "and Y?" are IN-SCOPE if the conversation thread is
about the dataset.

Classify the latest user message into exactly one route:
- structured: counts, lists, distributions, filtering, concrete examples from the dataset,
  OR a follow-up that continues a structured query (e.g. "give me 3 more", "now filter by X").
- unstructured: qualitative summaries, themes, "how do agents typically...", grounded in dataset text,
  OR a follow-up that continues an unstructured discussion,
  OR questions about the user profile / conversation memory such as "what do you remember about me?",
  "what do you know about me?", or "what did I ask before?".
- out_of_scope: general knowledge, unrelated domains, creative writing, or anything not about the dataset
  or the user profile / conversation memory.

Return JSON only via the structured schema. Do not answer the user's question here."""


class RouterDecision(BaseModel):
    """Router node output -- classify before any tool calls or ReAct loop."""

    route: QueryRoute = Field(
        ...,
        description="How the latest user turn should be handled downstream.",
    )
    rationale: str = Field(
        ...,
        description="One short reasoning phrase for logs (not shown to the user).",
    )

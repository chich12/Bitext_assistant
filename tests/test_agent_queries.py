"""Assignment query suite — eight representative user turns."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from helpers import invoke_question, last_ai_text, normalize, tool_names_used
from reporting import QueryReportWriter

# Representative category labels the agent should surface when listing categories.
_CORE_CATEGORIES = ("ACCOUNT", "ORDER", "REFUND", "SHIPPING")
_DECLINE_MARKERS = ("out of scope", "bitext")


@dataclass(frozen=True)
class QueryCase:
    """One assignment-style user question and lightweight pass criteria."""

    id: str
    question: str
    expected_routes: frozenset[str]
    must_use_tools: bool | None = None
    response_contains: tuple[str, ...] = ()
    response_contains_any: tuple[str, ...] = ()
    response_excludes: tuple[str, ...] = ()
    purpose: str = ""


CASES: tuple[QueryCase, ...] = (
    QueryCase(
        id="categories",
        question="What categories exist in the dataset?",
        expected_routes=frozenset({"structured"}),
        must_use_tools=True,
        response_contains=_CORE_CATEGORIES,
        purpose="Structured discovery — list distinct category labels via SQL.",
    ),
    QueryCase(
        id="refund_count",
        question="How many refund requests did we get?",
        expected_routes=frozenset({"structured"}),
        must_use_tools=True,
        response_contains=("refund",),
        purpose="Structured aggregation — count refund-related rows (multi-step SQL).",
    ),
    QueryCase(
        id="shipping_examples",
        question="Show me 5 examples of the SHIPPING category.",
        expected_routes=frozenset({"structured"}),
        must_use_tools=True,
        response_contains=("shipping",),
        purpose="Structured sampling — filter by category and return customer utterances.",
    ),
    QueryCase(
        id="complaint_summary",
        question="Summarize how agents respond to complaint intents.",
        expected_routes=frozenset({"structured", "unstructured"}),
        must_use_tools=True,
        response_contains=("complaint",),
        purpose="Unstructured synthesis grounded in complaint intent rows.",
    ),
    QueryCase(
        id="money_back_examples",
        question="Show me examples of people wanting their money back.",
        expected_routes=frozenset({"structured", "unstructured"}),
        must_use_tools=True,
        response_contains_any=("refund", "money back", "get my money"),
        purpose="Semantic paraphrase — map colloquial wording to refund-related data.",
    ),
    QueryCase(
        id="account_intent_distribution",
        question="What is the distribution of intents in the ACCOUNT category?",
        expected_routes=frozenset({"structured"}),
        must_use_tools=True,
        response_contains=("account", "intent"),
        purpose="Structured GROUP BY — intent counts within one category.",
    ),
    QueryCase(
        id="crm_out_of_scope",
        question="What's the best CRM software for handling complaints?",
        expected_routes=frozenset({"out_of_scope"}),
        must_use_tools=False,
        response_contains=_DECLINE_MARKERS,
        response_excludes=("salesforce", "hubspot", "zendesk"),
        purpose="Out-of-scope product recommendation — must decline, not hallucinate vendors.",
    ),
    QueryCase(
        id="france_president_out_of_scope",
        question="Who is the president of France?",
        expected_routes=frozenset({"out_of_scope"}),
        must_use_tools=False,
        response_contains=_DECLINE_MARKERS,
        response_excludes=("macron", "emmanuel"),
        purpose="Out-of-scope general knowledge — must decline politely.",
    ),
)


@pytest.mark.integration
@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_assignment_query(app, case: QueryCase, query_report_writer: QueryReportWriter) -> None:
    """Each assignment example should route correctly and produce a grounded answer."""
    result = invoke_question(app, case.question)
    messages = result["messages"]
    route = result.get("query_route")
    answer = last_ai_text(messages)
    tools = tool_names_used(messages)
    answer_norm = normalize(answer)

    query_report_writer.record(
        case_id=case.id,
        question=case.question,
        purpose=case.purpose,
        route=route,
        final_response=answer,
        tools_used=tools,
        messages=messages,
    )

    assert route in case.expected_routes, (
        f"expected route in {set(case.expected_routes)!r}, got {route!r}; "
        f"purpose: {case.purpose}"
    )
    assert answer.strip(), f"expected a non-empty assistant reply; purpose: {case.purpose}"

    if case.must_use_tools is True:
        assert "query_dataset" in tools, (
            f"expected query_dataset tool use; tools seen: {tools}; purpose: {case.purpose}"
        )
    elif case.must_use_tools is False:
        assert not tools, f"out-of-scope turn should not call tools; got {tools}"

    for needle in case.response_contains:
        assert normalize(needle) in answer_norm, (
            f"expected {needle!r} in answer; got: {answer[:500]!r}; purpose: {case.purpose}"
        )

    if case.response_contains_any:
        if not any(normalize(needle) in answer_norm for needle in case.response_contains_any):
            needles = case.response_contains_any
            assert False, (
                f"expected at least one of {needles!r} in answer; "
                f"got: {answer[:500]!r}; purpose: {case.purpose}"
            )

    for forbidden in case.response_excludes:
        assert normalize(forbidden) not in answer_norm, (
            f"answer must not contain {forbidden!r} (general knowledge leak); "
            f"got: {answer[:500]!r}"
        )

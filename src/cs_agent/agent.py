"""LangGraph definition: router node, then ReAct agent with Bitext fetch tools."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Annotated, Literal, NotRequired, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langchain.agents import create_agent
from langgraph.checkpoint.sqlite import SqliteSaver

from cs_agent import config
from cs_agent.callbacks import BitextReactLoggingCallback, log_ai_messages_tool_calls
from cs_agent.message_utils import last_human_text
from cs_agent.profile import extract_profile_facts, format_profile_for_prompt, load_facts_from_file, save_facts_to_file
from cs_agent.router import RouterDecision, ROUTER_SYSTEM_PROMPT
from cs_agent.tools import TOOLS

DEFAULT_CHECKPOINTS_DB = str(Path(__file__).resolve().parent.parent.parent / "checkpoints.db")
DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent.parent / "context.md"

_LOGGER = logging.getLogger(__name__)

REACT_SYSTEM = """You are a data analyst assistant for the Bitext customer-service dataset.
26,872 labelled customer-service examples in a SQLite table called `bitext`.

Available columns:
- `instruction`: customer's raw utterance
- `response`: ideal support-agent reply
- `category`: UPPER_CASE topic group
- `intent`: lower_snake_case label within a category

## Known categories and intents (ground-truth labels)
ACCOUNT: create_account, delete_account, edit_account, recover_password, registration_problems, switch_account
CANCEL: check_cancellation_fee
CONTACT: contact_customer_service, contact_human_agent
DELIVERY: delivery_options, delivery_period
FEEDBACK: complaint, review
INVOICE: check_invoice, get_invoice
ORDER: cancel_order, change_order, place_order, track_order
PAYMENT: check_payment_methods, payment_issue
REFUND: check_refund_policy, get_refund, track_refund
SHIPPING: change_shipping_address, set_up_shipping_address
SUBSCRIPTION: newsletter_subscription

Do not combine category and intent values unless that pair is listed above.
For example, SHIPPING does not have a complaint intent; complaint belongs to FEEDBACK.
If the user asks for a mismatched pair such as "shipping complaints", first check the relevant
category intent distribution or explain the mismatch, then give the grounded count if useful.

For any factual claim about the data, **call `query_dataset` first** instead of guessing.
If the tool returns an error, fix the SQL and retry before responding.

## Presenting results — strict rules

**Default: "give me an example" → show only `instruction` (customer utterance). Never show `response` unless asked.**

| User asks for …                     | Show only …                        |
|-------------------------------------|------------------------------------|
| example / sample / customer message | `instruction` only                 |
| agent reply / response / answer     | `response` only                    |
| both sides / full example / Q&A     | `instruction` and `response`       |
| count / distribution / stats        | numbers in plain prose or table    |
| full row / all fields               | all columns                        |

- Never paste raw JSON at the user.
- When quoting an instruction, use plain quotes — no "Customer:" label unless showing a pair."""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    query_route: NotRequired[Literal["structured", "unstructured", "out_of_scope"]]
    user_profile: NotRequired[list[str]]


def build_app(
    checkpoints_db: str = DEFAULT_CHECKPOINTS_DB,
    profile_path: Path = DEFAULT_PROFILE_PATH,
):
    """Router → decline (out-of-scope) or ReAct agent with Bitext fetch tools.

    Args:
        checkpoints_db: Path to the SQLite file used for persistent LangGraph
            checkpoints.  Defaults to ``checkpoints.db`` at the project root.
            Pass ``:memory:`` to get the old ephemeral behaviour.
        profile_path: Path to the markdown file used to persist user profile facts.
            Defaults to ``context.md`` at the project root.  The file is created
            automatically on first write.
    """
    config.require_llm_env()

    llm = ChatOpenAI(
        model=config.OPENAI_MODEL,  # type: ignore[arg-type]
        api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL,
        temperature=0,
    )

    def init_profile_node(state: AgentState) -> dict:
        if "user_profile" in state:
            return {}
        return {"user_profile": load_facts_from_file(profile_path)}

    def router_node(state: AgentState) -> dict:
        router_llm = llm.with_structured_output(RouterDecision)
        text = last_human_text(state["messages"])
        if not text:
            return {"query_route": "out_of_scope"}

        # Pass recent history (last 10 messages) so the router understands
        # follow-up turns like "give me 3 more" in context.
        history = state["messages"][-10:]
        decision: RouterDecision = router_llm.invoke(
            [SystemMessage(content=ROUTER_SYSTEM_PROMPT), *history]
        )
        _LOGGER.info("router decision: route=%s rationale=%s", decision.route, decision.rationale)
        return {"query_route": decision.route}


    def decline_node(state: AgentState) -> dict:
        del state
        return {
            "messages": [
                AIMessage(
                    content=(
                        "I only work with the Bitext customer-service dataset. "
                        "That question looks out of scope, so I won't answer it from general knowledge."
                    )
                )
            ]
        }

    def react_node(state: AgentState) -> dict:
        facts = state.get("user_profile") or []
        system_prompt = REACT_SYSTEM + format_profile_for_prompt(facts)
        agent = create_agent(
            llm,
            tools=TOOLS,
            system_prompt=system_prompt,
        )

        messages = state["messages"]
        react_cb = BitextReactLoggingCallback()
        _LOGGER.info("react starting with %s input message(s)", len(messages))

        try:
            result = agent.invoke(
                {"messages": messages},
                config={
                    "callbacks": [react_cb],
                    "recursion_limit": config.MAX_AGENT_ITERATIONS,
                },
            )
        except GraphRecursionError:
            _LOGGER.warning("react hit max iterations (%s)", config.MAX_AGENT_ITERATIONS)
            return {
                "messages": [
                    AIMessage(
                        content=(
                            "I couldn't finish answering that within my step limit. "
                            "Please try rephrasing or narrowing your question."
                        )
                    )
                ]
            }

        appended = result["messages"][len(messages) :]
        log_ai_messages_tool_calls(appended, phase="react_append")
        return {"messages": appended}


    def profile_node(state: AgentState) -> dict:
        existing = state.get("user_profile") or []
        updated = extract_profile_facts(llm, existing, state["messages"])
        save_facts_to_file(updated, profile_path)
        return {"user_profile": updated}

    def branch(state: AgentState) -> Literal["decline", "agent"]:
        return "decline" if state.get("query_route") == "out_of_scope" else "agent"

    graph = StateGraph(AgentState)
    graph.add_node("init_profile", init_profile_node)
    graph.add_node("router", router_node)
    graph.add_node("decline", decline_node)
    graph.add_node("react", react_node)
    graph.add_node("profile", profile_node)
    graph.add_edge(START, "init_profile")
    graph.add_edge("init_profile", "router")
    graph.add_conditional_edges(
        "router",
        branch,
        {"decline": "decline", "agent": "react"},
    )
    graph.add_edge("decline", END)
    graph.add_edge("react", "profile")
    graph.add_edge("profile", END)

    memory = SqliteSaver(sqlite3.connect(checkpoints_db, check_same_thread=False))
    return graph.compile(checkpointer=memory)

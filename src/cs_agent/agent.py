"""LangGraph definition: router node, then ReAct agent with Bitext fetch tools."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Annotated, Literal, NotRequired, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langchain.agents import create_agent
from langgraph.checkpoint.sqlite import SqliteSaver

from cs_agent import config
from cs_agent.callbacks import BitextReactLoggingCallback, log_ai_messages_tool_calls
from cs_agent.router import RouterDecision, ROUTER_SYSTEM_PROMPT
from cs_agent.tools import TOOLS

DEFAULT_CHECKPOINTS_DB = str(Path(__file__).resolve().parent.parent.parent / "checkpoints.db")

_LOGGER = logging.getLogger(__name__)

REACT_SYSTEM = """You are a data analyst assistant for the Bitext customer-service dataset.
~26 872 labelled customer-service examples in a SQLite table called `bitext`.

## Known categories and intents (ground-truth labels)
ACCOUNT:          create_account, delete_account, edit_account, switch_account
CANCELLATION_FEE: check_cancellation_fee
DELIVERY:         delivery_options
FEEDBACK:         complaint, review
INVOICE:          check_invoice, get_invoice
NEWSLETTER:       newsletter_subscription
ORDER:            cancel_order, change_order, place_order
PAYMENT:          check_payment_methods, payment_issue
REFUND:           check_refund_policy, track_refund
SHIPPING:         change_shipping_address, set_up_shipping_address
(Additional intents exist — use SELECT DISTINCT intent FROM bitext to see all.)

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


def _last_human_text(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            content = m.content
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts: list[str] = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(str(block.get("text", "")))
                return "\n".join(parts).strip()
            return str(content)
    return ""


def build_app(checkpoints_db: str = DEFAULT_CHECKPOINTS_DB):
    """Router → decline (out-of-scope) or ReAct agent with Bitext fetch tools.

    Args:
        checkpoints_db: Path to the SQLite file used for persistent LangGraph
            checkpoints.  Defaults to ``checkpoints.db`` at the project root.
            Pass ``:memory:`` to get the old ephemeral behaviour.
    """
    config.require_llm_env()

    llm = ChatOpenAI(
        model=config.OPENAI_MODEL,  # type: ignore[arg-type]
        api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL,
        temperature=0,
    )

    def router_node(state: AgentState) -> dict:
        router_llm = llm.with_structured_output(RouterDecision)
        text = _last_human_text(state["messages"]).strip()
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
        agent = create_agent(
            llm,
            tools=TOOLS,
            system_prompt=REACT_SYSTEM,
        )

        messages = state["messages"]
        react_cb = BitextReactLoggingCallback()
        _LOGGER.info("react starting with %s input message(s)", len(messages))
        for idx, msg in enumerate(messages):
            content = getattr(msg, "content", "")
            snippet = content[:200] if isinstance(content, str) else repr(content)[:200]
            suffix = ("…" if len(content if isinstance(content, str) else repr(content)) > 200 else "")
            _LOGGER.debug("react.input[%s] type=%s %s%s", idx, type(msg).__name__, snippet, suffix)

        result = agent.invoke(
            {"messages": messages},
            config={
                "callbacks": [react_cb],
                "recursion_limit": config.MAX_AGENT_ITERATIONS,
            },
        )

        appended = result["messages"][len(messages) :]
        log_ai_messages_tool_calls(appended, phase="react_append")
        return {"messages": appended}


    def branch(state: AgentState) -> Literal["decline", "agent"]:
        return "decline" if state.get("query_route") == "out_of_scope" else "agent"

    graph = StateGraph(AgentState)
    graph.add_node("router", router_node)
    graph.add_node("decline", decline_node)
    graph.add_node("react", react_node)
    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        branch,
        {"decline": "decline", "agent": "react"},
    )
    graph.add_edge("decline", END)
    graph.add_edge("react", END)

    memory = SqliteSaver(sqlite3.connect(checkpoints_db, check_same_thread=False))
    return graph.compile(checkpointer=memory)

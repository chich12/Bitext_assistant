"""LangGraph definition: router node, then ReAct agent with Bitext fetch tools."""

from __future__ import annotations

import logging
from typing import Annotated, Literal, NotRequired, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langchain.agents import create_agent

from cs_agent import config
from cs_agent.callbacks import BitextReactLoggingCallback, log_ai_messages_tool_calls
from cs_agent.router import RouterDecision, ROUTER_SYSTEM_PROMPT
from cs_agent.tools import TOOLS

_LOGGER = logging.getLogger(__name__)

REACT_SYSTEM = """You are a data analyst assistant for the Bitext customer-service dataset.

**About the dataset:**
The Bitext Customer Support LLM Chatbot Training Dataset contains ~27 000 labelled examples of
customer-service conversations. Each row has:
- `request`  — the customer's utterance (what the customer wrote)
- `response` — the ideal support-agent reply
- `category` — broad topic group (e.g. REFUND, ORDER, ACCOUNT, SHIPPING, FEEDBACK)
- `intent`   — fine-grained action label within a category (e.g. get_refund, track_refund,
               cancel_order, change_shipping_address)
You have tools to read **grounded rows** from this dataset (`fetch_intent`, `fetch_category`).
For any factual claim about category/intent text, examples, or patterns in the data,
**call tools first** instead of guessing.

Tools return at most the requested number of rows; if the user needs full-dataset statistics
(e.g. exact global counts), say that the current tools only return bounded samples unless combined
with explicit counting logic in a follow-up iteration.

If a tool returns zero matches, say so and suggest nearby labels (e.g. refund-related intents).

**Presenting results — always strip to what the user asked for:**
- User asks for an example utterance / customer message → return only the `request` field, quoted.
- User asks for a response / agent reply → return only the `response` field.
- User asks for a category or intent label → return only those fields.
- User asks for a full row or all fields → return the complete record.
- Never dump the raw JSON structure at the user unless they explicitly request it.
- Summarise counts and patterns in plain prose; do not paste large JSON blocks."""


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


def build_app():
    """Router → decline (out-of-scope) or ReAct agent with Bitext fetch tools."""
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
        decision: RouterDecision = router_llm.invoke(
            [
                SystemMessage(content=ROUTER_SYSTEM_PROMPT),
                HumanMessage(content=text),
            ]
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
    return graph.compile()

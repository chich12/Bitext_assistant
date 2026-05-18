"""LangGraph definition: router node (step 1). ReAct + tools will attach later."""

from __future__ import annotations

from typing import Annotated, Literal, NotRequired, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from cs_agent import config
from cs_agent.router import RouterDecision, ROUTER_SYSTEM_PROMPT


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
    """Minimal graph: router → decline (out-of-scope) or stub “agent later” reply."""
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
        # FIXME: wrap into log/verbose output
        print(f"Router decision: {decision}")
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

    def stub_downstream_node(state: AgentState) -> dict:
        route = state.get("query_route", "structured")
        return {
            "messages": [
                AIMessage(
                    content=(
                        f"Router: `{route}`. "
                        "Downstream ReAct agent + tools are not wired yet — next iteration."
                    )
                )
            ]
        }

    def branch(state: AgentState) -> Literal["decline", "stub"]:
        return "decline" if state.get("query_route") == "out_of_scope" else "stub"

    graph = StateGraph(AgentState)
    graph.add_node("router", router_node)
    graph.add_node("decline", decline_node)
    graph.add_node("stub_downstream", stub_downstream_node)
    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        branch,
        {"decline": "decline", "stub": "stub_downstream"},
    )
    graph.add_edge("decline", END)
    graph.add_edge("stub_downstream", END)
    return graph.compile()

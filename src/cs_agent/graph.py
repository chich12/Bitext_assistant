"""LangGraph definition: router node, then ReAct agent (tools list empty until next iteration)."""

from __future__ import annotations

from typing import Annotated, Literal, NotRequired, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent

from cs_agent import config
from cs_agent.router import RouterDecision, ROUTER_SYSTEM_PROMPT

REACT_SYSTEM_NO_TOOLS = """You are a data analyst assistant for the Bitext customer-service dataset.

You currently have **no tools** connected (no dataset access). Do **not** invent counts, category lists,
example rows, or distributions.

If the user asks for grounded answers from the data, explain briefly what you would compute once tools
exist (e.g. filter by intent, aggregate), and ask them to wait for the next iteration.
Otherwise you may still paraphrase their objective and suggest an analysis plan at a high level."""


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
    """Router → decline (out-of-scope) or `create_react_agent` with **no tools** (sanity-check)."""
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

    def react_node(
        state: AgentState,
        runtime_config: RunnableConfig | None = None,
    ) -> dict:
        react_app = create_react_agent(
            llm,
            tools=[],
            prompt=REACT_SYSTEM_NO_TOOLS,
        )

        MAX_AGENT_ITERATIONS = 12

        messages = state["messages"]
        # FIXME: wrap into log/verbose output
        print(f"React node input messages: {messages}")
        result = react_app.invoke({"messages": messages})
        return {"messages": result["messages"][len(messages):]}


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

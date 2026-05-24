"""LangGraph definition: router node, then ReAct agent with Bitext fetch tools."""

from __future__ import annotations

from typing import Annotated, Literal, NotRequired, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langchain.agents import create_agent

from cs_agent import config
from cs_agent.router import RouterDecision, ROUTER_SYSTEM_PROMPT
from cs_agent.tools import TOOLS

REACT_SYSTEM = """You are a data analyst assistant for the Bitext customer-service dataset.

You have tools to read **grounded rows** from the Bitext dataset (`fetch_intent`,
`fetch_category`). For any factual claim about category/intent text, examples, or patterns in the
data, **call tools first** instead of guessing.

Tools return at most the requested number of rows; if the user needs full-dataset statistics
(e.g. exact global counts), say that the current tools only return bounded samples unless combined
with explicit counting logic in a follow-up iteration.

If a tool returns zero matches, say so and suggest nearby labels (e.g. refund-related intents)."""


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
        agent = create_agent(
            llm,
            tools=TOOLS,
            prompt=REACT_SYSTEM,
        )

        messages = state["messages"]
        # FIXME: wrap into log/verbose output
        print(f"React node input messages: {messages}")
        result = agent.invoke({"messages": messages})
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

"""Regression checks for router prompt scope boundaries."""

from cs_agent.router import ROUTER_SYSTEM_PROMPT


def test_router_prompt_allows_user_profile_memory_questions() -> None:
    """Profile-memory requests should reach the agent, not the decline path."""
    prompt = ROUTER_SYSTEM_PROMPT.lower()

    assert "user profile" in prompt
    assert "what do you remember about me" in prompt
    assert "what do you know about me" in prompt

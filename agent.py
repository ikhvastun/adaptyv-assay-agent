"""Façade over the multi-agent coordinator.

The interesting part here is `_extract_answer`. A supervisor run returns
the whole inter-agent conversation, and the last message is frequently
the *supervisor's* summary rather than the specialist's answer — often
empty, sometimes content-free filler like "the analysis is complete".
Taking `messages[-1]` therefore shows the user nothing, intermittently
and unreproducibly.

The fix is structural rather than textual: prefer the most recent message
authored by a named specialist with no pending tool calls. Judging by
whether the text *looks* like filler is a losing game; judging by who
wrote it is reliable.
"""

from langchain_core.messages import AIMessage, HumanMessage

from agents import get_coordinator
from utils.state import reset_plots, shared_state

SUPERVISOR_NAME = "supervisor"

NO_ANSWER = (
    "The agents finished without producing a response. Try rephrasing the "
    "request, or ask for one thing at a time."
)


def _has_visible_text(content) -> bool:
    """True if the content carries text a user would actually see."""
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return any(
            (isinstance(part, dict) and str(part.get("text", "")).strip())
            or (isinstance(part, str) and part.strip())
            for part in content
        )
    return False


def _is_specialist_answer(message) -> bool:
    """A substantive reply from a named specialist, not a handoff."""
    if not isinstance(message, AIMessage):
        return False
    if message.name in (None, SUPERVISOR_NAME):
        return False
    if getattr(message, "tool_calls", None):
        return False  # handoff scaffolding, not an answer
    return _has_visible_text(message.content)


def _extract_answer(messages):
    """Most user-facing answer in a supervisor run, or None."""
    for message in reversed(messages):
        if _is_specialist_answer(message):
            return message.content
    # No specialist spoke — e.g. the coordinator declined an out-of-scope
    # request directly, which is a legitimate answer.
    for message in reversed(messages):
        if isinstance(message, AIMessage) and _has_visible_text(message.content):
            return message.content
    return None


def _flatten(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            part["text"] if isinstance(part, dict) and "text" in part else part
            for part in content
            if isinstance(part, str) or (isinstance(part, dict) and "text" in part)
        ]
        return "\n".join(str(p) for p in parts)
    return str(content)


def ask_agent(query: str, history: list | None = None) -> tuple[str, list[str]]:
    """Run one turn. Returns (answer_text, plot_paths_created_this_turn)."""
    reset_plots()

    messages = []
    for entry in history or []:
        if entry["role"] == "user":
            messages.append(HumanMessage(content=entry["content"]))
        elif entry["role"] == "assistant":
            messages.append(AIMessage(content=entry["content"]))
    messages.append(HumanMessage(content=query))

    result = get_coordinator().invoke({"messages": messages})
    answer = _extract_answer(result.get("messages", []))
    text = _flatten(answer) if answer is not None else NO_ANSWER
    return text, list(shared_state["plot_paths"])

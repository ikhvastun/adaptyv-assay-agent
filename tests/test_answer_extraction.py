"""The supervisor's last word is often not the answer.

Every case here is a shape observed while debugging a supervisor system:
an empty final message, content-free filler, handoff scaffolding, and a
legitimate direct reply from the coordinator. Selecting `messages[-1]`
gets three of the four wrong, intermittently.
"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import _extract_answer, _flatten, _has_visible_text


def test_prefers_specialist_over_empty_supervisor_final():
    messages = [
        HumanMessage(content="fit the curves"),
        AIMessage(name="supervisor", content="",
                  tool_calls=[{"name": "transfer_to_assay_agent", "args": {}, "id": "1"}]),
        ToolMessage(name="transfer_to_assay_agent", content="ok", tool_call_id="1"),
        AIMessage(name="assay_agent", content="| VAR_A | 5.07 nM | PASS |"),
        AIMessage(name="supervisor", content=""),
    ]
    assert _extract_answer(messages) == "| VAR_A | 5.07 nM | PASS |"


def test_prefers_specialist_over_filler_supervisor_final():
    """The failure that survives a naive non-empty check: the supervisor's
    message has text, it just doesn't contain the result."""
    messages = [
        HumanMessage(content="fit the curves"),
        AIMessage(name="assay_agent", content="| VAR_A | 5.07 nM | PASS |"),
        AIMessage(name="supervisor",
                  content="The curves have been fitted. What next?"),
    ]
    assert _extract_answer(messages) == "| VAR_A | 5.07 nM | PASS |"


def test_skips_handoff_scaffolding_from_specialist():
    messages = [
        HumanMessage(content="hi"),
        AIMessage(name="assay_agent", content="Transferring back to supervisor",
                  tool_calls=[{"name": "transfer_back", "args": {}, "id": "1"}]),
        AIMessage(name="supervisor", content="Real answer with the data."),
    ]
    assert _extract_answer(messages) == "Real answer with the data."


def test_falls_back_to_supervisor_when_no_specialist_spoke():
    """Out-of-scope requests are answered by the coordinator directly."""
    messages = [
        HumanMessage(content="predict the structure of VAR_A"),
        AIMessage(name="supervisor",
                  content="This system cannot predict structures."),
    ]
    assert _extract_answer(messages).startswith("This system cannot")


def test_last_specialist_wins_in_compound_request():
    messages = [
        HumanMessage(content="fit everything then plot the best"),
        AIMessage(name="assay_agent", content="5 of 8 passed."),
        AIMessage(name="drawing_agent", content="Plotted VAR_H. PLOT:plots/x.png"),
        AIMessage(name="supervisor", content="Done."),
    ]
    assert _extract_answer(messages).startswith("Plotted VAR_H")


def test_returns_none_when_nothing_substantive():
    messages = [HumanMessage(content="hi"), AIMessage(name="supervisor", content="")]
    assert _extract_answer(messages) is None


def test_handles_gemini_list_content_blocks():
    messages = [
        HumanMessage(content="fit"),
        AIMessage(name="assay_agent", content=[{"type": "text", "text": "KD 5 nM"}]),
        AIMessage(name="supervisor", content=[{"type": "text", "text": ""}]),
    ]
    assert _flatten(_extract_answer(messages)) == "KD 5 nM"


def test_visible_text_detection():
    assert _has_visible_text("hello")
    assert not _has_visible_text("   ")
    assert not _has_visible_text("")
    assert not _has_visible_text(None)
    assert not _has_visible_text([])
    assert _has_visible_text([{"type": "text", "text": "x"}])
    assert not _has_visible_text([{"type": "text", "text": ""}])

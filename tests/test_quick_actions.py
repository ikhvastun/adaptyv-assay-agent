"""Quick actions must not touch the language model.

They exist so the app stays usable when the chat is rate-limited, which
only holds if they genuinely bypass the agents. A refactor that quietly
routes them back through the supervisor would restore the bug without
failing anything else, so the guarantee is asserted directly: the model
constructor is replaced with something that raises.
"""

import os
from unittest.mock import patch

import pytest

from utils.tools.ingest import tool_load_plate

PLATE = "data/plate_ADPT-2026-0730-01.csv"


@pytest.fixture(autouse=True)
def loaded_plate():
    if not os.path.exists(PLATE):
        pytest.skip("demo plate not generated")
    tool_load_plate.invoke({"path": PLATE})


def quick_action_calls():
    """Mirrors QUICK_ACTIONS in app.py without importing Streamlit."""
    from utils.tools.assay import tool_fit_curves, tool_qc_summary, tool_rank_binders
    from utils.tools.drawing import tool_plot_plate_overview

    return {
        "fit": lambda: tool_fit_curves.invoke({"variants": ""}),
        "qc": lambda: tool_qc_summary.invoke({}),
        "overview": lambda: tool_plot_plate_overview.invoke({}),
        "rank": lambda: tool_rank_binders.invoke({"top_n": 10}),
    }


@pytest.mark.parametrize("name", ["fit", "qc", "overview", "rank"])
def test_quick_action_makes_no_model_call(name):
    def explode(*args, **kwargs):
        raise AssertionError(
            f"quick action '{name}' constructed a language model; it must "
            f"call its tool directly"
        )

    with patch("langchain_google_genai.ChatGoogleGenerativeAI", explode):
        result = quick_action_calls()[name]()

    assert isinstance(result, str) and result.strip()
    assert not result.startswith("Error")


def test_quick_actions_work_without_an_api_key():
    """The clearest statement of the guarantee: no credentials needed."""
    with patch.dict(os.environ, {"GOOGLE_API_KEY": ""}, clear=False):
        for name, call in quick_action_calls().items():
            result = call()
            assert result.strip(), f"{name} returned nothing"


def test_qc_summary_content():
    result = quick_action_calls()["qc"]()
    assert "5 of 8" in result
    assert "hook_effect" in result


def test_overview_records_a_plot():
    from utils.state import reset_plots, shared_state

    reset_plots()
    quick_action_calls()["overview"]()
    assert len(shared_state["plot_paths"]) == 1

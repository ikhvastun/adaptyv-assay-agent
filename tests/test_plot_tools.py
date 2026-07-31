"""Plot tools must survive being called repeatedly in one process.

Regression: the tools originally drew through pyplot's implicit current
figure. Asking for three variants "in separate graphs" made the agent
call tool_plot_curves three times in one turn, and the second call drew
into stale axes left by the first, raising

    ValueError: Argument must be an image or collection in this Axes

Every tool now owns an explicit Figure and never consults gca().
"""

import os

import matplotlib.pyplot as plt
import pytest

from utils.tools.drawing import (
    tool_plot_curves,
    tool_plot_kd_comparison,
    tool_plot_plate_overview,
)
from utils.tools.ingest import tool_load_plate

PLATE = "data/plate_ADPT-2026-0730-01.csv"


@pytest.fixture(autouse=True)
def loaded_plate():
    if not os.path.exists(PLATE):
        pytest.skip("demo plate not generated")
    tool_load_plate.invoke({"path": PLATE})
    yield
    plt.close("all")


def _path_from(result: str) -> str:
    assert "PLOT:" in result, result
    return result.split("PLOT:")[1].strip()


def test_repeated_curve_plots_in_one_process():
    """The exact failing sequence: one figure per variant, back to back."""
    paths = []
    for variant in ["VAR_H", "VAR_A", "VAR_G"]:
        result = tool_plot_curves.invoke({"variants": variant, "title": variant})
        paths.append(_path_from(result))

    assert len(set(paths)) == 3, "each call must write its own file"
    for path in paths:
        assert os.path.exists(path)
        assert os.path.getsize(path) > 1000


def test_mixed_tool_types_back_to_back():
    """Overview uses subplots(), curves uses a single axes. Interleaving them
    is what corrupted the pyplot state machine."""
    first = _path_from(tool_plot_plate_overview.invoke({}))
    second = _path_from(tool_plot_curves.invoke({"variants": "VAR_A"}))
    third = _path_from(tool_plot_kd_comparison.invoke({"top_n": 5}))
    fourth = _path_from(tool_plot_plate_overview.invoke({}))

    for path in (first, second, third, fourth):
        assert os.path.exists(path) and os.path.getsize(path) > 1000


def test_figures_are_closed_after_each_call():
    """Leaked figures accumulate and eventually warn or exhaust memory."""
    plt.close("all")
    for variant in plate_variants():
        tool_plot_curves.invoke({"variants": variant})
    assert plt.get_fignums() == [], "tools must close the figures they open"


def plate_variants():
    from utils.state import plate_manager

    return plate_manager.variants[:4]


def test_concurrent_plot_calls():
    """Regression: agents issue tool calls in parallel, and matplotlib's
    font cache and mathtext parser are process-global mutable state.
    Concurrent rendering corrupted them, surfacing as `IndexError: pop from
    empty list` or a mathtext ParseException on an ordinary title.

    Sequential calls never reproduced it, which is why the first round of
    plot tests passed while the app crashed.
    """
    from concurrent.futures import ThreadPoolExecutor

    def draw(variant):
        return tool_plot_curves.invoke(
            {"variants": variant, "title": f"Dose-Response Curve for {variant}"}
        )

    variants = ["VAR_H", "VAR_A", "VAR_G", "VAR_B", "VAR_F", "VAR_C"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(draw, variants))

    paths = [_path_from(r) for r in results]
    assert len(set(paths)) == len(variants)
    for path in paths:
        assert os.path.exists(path) and os.path.getsize(path) > 1000


def test_concurrent_mixed_tools():
    """Different figure shapes rendered concurrently — subplots grids and
    single axes contending for the same global state."""
    from concurrent.futures import ThreadPoolExecutor

    calls = [
        lambda: tool_plot_curves.invoke({"variants": "VAR_A"}),
        lambda: tool_plot_plate_overview.invoke({}),
        lambda: tool_plot_kd_comparison.invoke({"top_n": 5}),
        lambda: tool_plot_curves.invoke({"variants": "VAR_H,VAR_B"}),
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [f.result() for f in [pool.submit(c) for c in calls]]

    for result in results:
        assert os.path.exists(_path_from(result))


def test_unknown_variant_reports_available_ones():
    result = tool_plot_curves.invoke({"variants": "NOPE"})
    assert "Error" in result
    assert "VAR_A" in result


def test_plot_paths_recorded_in_shared_state():
    from utils.state import reset_plots, shared_state

    reset_plots()
    tool_plot_curves.invoke({"variants": "VAR_A"})
    tool_plot_kd_comparison.invoke({"top_n": 3})
    assert len(shared_state["plot_paths"]) == 2

"""Figure saving shared by the drawing tools."""

import os
import threading
from contextlib import contextmanager
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PLOT_DIR = "plots"

# matplotlib is not thread-safe: the font cache and mathtext parser are
# process-global mutable state. An agent asking for "three plots in
# separate graphs" issues the tool calls in parallel, and concurrent
# rendering corrupts that state — surfacing as `IndexError: pop from
# empty list` or a mathtext ParseException on a perfectly ordinary title.
# Rendering is fast, so serialising it costs nothing that matters.
_RENDER_LOCK = threading.Lock()


@contextmanager
def rendering():
    """Serialise figure creation, drawing and saving across threads."""
    with _RENDER_LOCK:
        yield

# Consistent colours so a variant keeps its identity across figures.
PALETTE = [
    "#4c72b0", "#dd8452", "#55a868", "#c44e52",
    "#8172b3", "#937860", "#da8bc3", "#8c8c8c",
]


def colour_for(index: int) -> str:
    return PALETTE[index % len(PALETTE)]


def save_fig(fig, prefix: str = "plot") -> str:
    """Write a Figure to disk and close it.

    Takes the figure explicitly rather than relying on pyplot's "current
    figure". Tools get called several times in a single agent turn, and
    the implicit state machine loses track: plt.scatter writes into
    whatever gca() returns, which after a previous plt.subplots() call is
    not the figure you just created. That surfaces as
    "Argument must be an image or collection in this Axes".
    """
    os.makedirs(PLOT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = os.path.join(PLOT_DIR, f"{prefix}-{stamp}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path

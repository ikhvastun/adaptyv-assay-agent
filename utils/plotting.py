"""Figure saving shared by the drawing tools."""

import os
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PLOT_DIR = "plots"

# Consistent colours so a variant keeps its identity across figures.
PALETTE = [
    "#4c72b0", "#dd8452", "#55a868", "#c44e52",
    "#8172b3", "#937860", "#da8bc3", "#8c8c8c",
]


def colour_for(index: int) -> str:
    return PALETTE[index % len(PALETTE)]


def save_current_fig(prefix: str = "plot") -> str:
    os.makedirs(PLOT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = os.path.join(PLOT_DIR, f"{prefix}-{stamp}.png")
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    return path

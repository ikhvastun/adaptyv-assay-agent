"""Render every variant on a plate with its fit and QC verdict.

A numeric test says the fit converged; only a plot says the curve looks
like binding. Useful as a sanity check before trusting the QC layer, and
as a preview of what the drawing agent will eventually produce.

Run:  uv run python scripts/preview_plate.py
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.curves import fit_dose_response, four_pl  # noqa: E402

PLATE = Path(__file__).parents[1] / "data" / "plate_ADPT-2026-0730-01.csv"
OUT = Path(__file__).parents[1] / "data" / "plate_preview.png"
SKIPROWS, SKIPFOOTER = 12, 4


def main():
    df = pd.read_csv(PLATE, skiprows=SKIPROWS, skipfooter=SKIPFOOTER, engine="python")
    conc = np.array([float(c) for c in df.columns[1:]])
    smooth = np.logspace(np.log10(conc.min()), np.log10(conc.max()), 200)

    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True)

    for ax, (_, row) in zip(axes.ravel(), df.iterrows()):
        name = row.iloc[0]
        signal = row.iloc[1:].to_numpy(dtype=float)
        fit = fit_dose_response(conc, signal)

        ax.scatter(conc, signal, s=28, zorder=3, color="tab:blue",
                   edgecolors="white", linewidths=0.5)
        ax.plot(smooth, four_pl(smooth, fit.bottom, fit.top, fit.ec50, fit.hill),
                color="tab:blue", alpha=0.6, linewidth=1.5)

        if fit.is_reliable:
            ax.axvline(fit.ec50, color="tab:green", linestyle="--",
                       alpha=0.7, linewidth=1)

        ok = fit.is_reliable
        ax.set_title(
            f"{name}   KD = {fit.format_kd()}   R² = {fit.r_squared:.3f}",
            fontsize=10, fontweight="bold",
            color="tab:green" if ok else "tab:red",
        )
        ax.text(
            0.04, 0.94,
            "PASS" if ok else "\n".join(fit.flags),
            transform=ax.transAxes, fontsize=8, va="top",
            bbox=dict(boxstyle="round,pad=0.3",
                      facecolor="honeydew" if ok else "mistyrose",
                      edgecolor="tab:green" if ok else "tab:red", alpha=0.9),
        )
        ax.set_xscale("log")
        ax.grid(True, linestyle=":", alpha=0.4)

    for ax in axes[-1]:
        ax.set_xlabel("Concentration (nM)", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Signal (mP)", fontsize=9)

    fig.suptitle("Plate ADPT-2026-0730-01 — dose-response fits and QC verdicts",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

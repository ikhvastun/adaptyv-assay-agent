"""Plotting tools — owned by the DrawingAgent.

Every tool builds its own Figure/Axes explicitly and never touches
pyplot's current-figure state. A single agent turn can call these tools
several times, and the implicit state machine does not survive that.

Dose-response plots are always log-x: concentrations span orders of
magnitude and a linear axis renders every curve as a wall at the origin.
"""

import matplotlib.pyplot as plt
import numpy as np
from langchain_core.tools import tool

from ..curves import fit_dose_response, four_pl
from ..plotting import colour_for, rendering, save_fig
from ..state import plate_manager, record_plot


def _requested(variants: str) -> list[str]:
    if not variants or not variants.strip():
        return plate_manager.variants
    asked = [v.strip() for v in variants.split(",") if v.strip()]
    return [v for v in asked if v in plate_manager.variants]


def _fit_for(name: str):
    if name not in plate_manager.fits:
        conc, signal = plate_manager.series_for(name)
        try:
            plate_manager.fits[name] = fit_dose_response(conc, signal)
        except Exception:
            return None
    return plate_manager.fits[name]


def _smooth_grid():
    conc = plate_manager.df["concentration"]
    return np.logspace(np.log10(conc.min()), np.log10(conc.max()), 200)


@tool
def tool_plot_curves(variants: str = "", title: str = "") -> str:
    """Plot dose-response curves for one or more variants on shared axes.

    Args:
        variants: comma-separated variant names, or empty for all.
        title: optional plot title.

    Points are the measurements; lines are the fitted 4PL model. Call this
    once per figure — to produce several separate figures, call it several
    times with different `variants`.
    """
    if not plate_manager.is_loaded:
        return "Error: no plate loaded. Load a plate export first."

    names = _requested(variants)
    if not names:
        return (
            f"Error: no matching variants. "
            f"Available: {', '.join(plate_manager.variants)}"
        )

    smooth = _smooth_grid()
    described = []

    with rendering():
        fig, ax = plt.subplots(figsize=(8, 5))
        for i, name in enumerate(names):
            conc, signal = plate_manager.series_for(name)
            colour = colour_for(i)
            fit = _fit_for(name)
            label = name if fit is None else f"{name} (KD {fit.format_kd()})"
            ax.scatter(conc, signal, s=30, color=colour, zorder=3,
                       edgecolors="white", linewidths=0.5, label=label)
            if fit is not None:
                ax.plot(smooth,
                        four_pl(smooth, fit.bottom, fit.top, fit.ec50, fit.hill),
                        color=colour, alpha=0.6, linewidth=1.5)
                described.append(f"{name} ({fit.format_kd()})")
            else:
                described.append(f"{name} (fit failed)")

        ax.set_xscale("log")
        ax.set_xlabel("Concentration (nM)")
        ax.set_ylabel("Signal (mP)")
        ax.set_title(title or f"Dose-response — {', '.join(names)}")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = save_fig(fig, prefix="curves")

    record_plot(path)
    return f"Plotted dose-response for {', '.join(described)}. PLOT:{path}"


@tool
def tool_plot_kd_comparison(top_n: int = 10, include_flagged: bool = False) -> str:
    """Bar chart comparing KD across variants, tightest binder first.

    Args:
        top_n: how many variants to show.
        include_flagged: include variants that failed QC (drawn in red).

    Variants with no reportable KD are always excluded — there is no bar
    to draw for a number that does not mean anything.
    """
    if not plate_manager.is_loaded:
        return "Error: no plate loaded."

    for name in plate_manager.variants:
        _fit_for(name)

    entries = [
        (name, fit)
        for name, fit in plate_manager.fits.items()
        if fit.reportable_kd is not None and (include_flagged or fit.is_reliable)
    ]
    if not entries:
        return "No variants have a reportable KD, so there is nothing to compare."

    entries.sort(key=lambda pair: pair[1].reportable_kd)
    entries = entries[:top_n]

    names = [n for n, _ in entries]
    kds = [f.reportable_kd for _, f in entries]
    colours = ["#55a868" if f.is_reliable else "#c44e52" for _, f in entries]

    with rendering():
        fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.9), 4.5))
        ax.bar(names, kds, color=colours)
        ax.set_yscale("log")
        ax.set_ylabel("KD (nM, log scale)")
        ax.set_title(f"Binding affinity — {len(names)} variant(s), tightest first")
        ax.grid(True, axis="y", linestyle=":", alpha=0.4)
        fig.tight_layout()
        path = save_fig(fig, prefix="kd")

    excluded = len(plate_manager.variants) - len(entries)
    record_plot(path)
    note = f" {excluded} variant(s) excluded (no reportable KD)." if excluded else ""
    return f"Compared KD across {len(names)} variant(s).{note} PLOT:{path}"


@tool
def tool_plot_plate_overview() -> str:
    """Grid of every variant on the plate with its fit and QC verdict.

    One panel per variant, colour-coded by whether it passed QC. Use this
    for a whole-plate view rather than plotting variants one at a time.
    """
    if not plate_manager.is_loaded:
        return "Error: no plate loaded."

    names = plate_manager.variants
    ncols = min(4, len(names))
    nrows = (len(names) + ncols - 1) // ncols

    smooth = _smooth_grid()
    n_pass = 0

    with rendering():
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.2 * nrows),
                                 squeeze=False)
        for ax, name in zip(axes.ravel(), names):
            conc, signal = plate_manager.series_for(name)
            fit = _fit_for(name)
            ax.scatter(conc, signal, s=22, color="#4c72b0", zorder=3,
                       edgecolors="white", linewidths=0.4)
            if fit is not None:
                ax.plot(smooth,
                        four_pl(smooth, fit.bottom, fit.top, fit.ec50, fit.hill),
                        color="#4c72b0", alpha=0.6, linewidth=1.4)
                ok = fit.is_reliable
                n_pass += ok
                ax.set_title(f"{name}   KD = {fit.format_kd()}", fontsize=9,
                             fontweight="bold",
                             color="#2e7d32" if ok else "#c62828")
                ax.text(0.04, 0.94, "PASS" if ok else "\n".join(fit.flags),
                        transform=ax.transAxes, fontsize=7, va="top",
                        bbox=dict(boxstyle="round,pad=0.3",
                                  facecolor="honeydew" if ok else "mistyrose",
                                  edgecolor="#2e7d32" if ok else "#c62828",
                                  alpha=0.9))
            else:
                ax.set_title(f"{name} — fit failed", fontsize=9, color="#c62828")
            ax.set_xscale("log")
            ax.grid(True, linestyle=":", alpha=0.4)

        for ax in axes.ravel()[len(names):]:
            ax.set_visible(False)
        for ax in axes[-1]:
            if ax.get_visible():
                ax.set_xlabel("Concentration (nM)", fontsize=8)
        for row in axes:
            row[0].set_ylabel("Signal (mP)", fontsize=8)

        plate = plate_manager.plate_id or "plate"
        fig.suptitle(f"{plate} — {n_pass}/{len(names)} passed QC",
                     fontsize=12, fontweight="bold")
        fig.tight_layout()
        path = save_fig(fig, prefix="overview")

    record_plot(path)
    return f"Plotted all {len(names)} variants; {n_pass} passed QC. PLOT:{path}"


drawing_tools = [tool_plot_curves, tool_plot_kd_comparison, tool_plot_plate_overview]

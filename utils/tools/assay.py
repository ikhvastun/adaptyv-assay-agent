"""Curve fitting and QC tools — owned by the AssayAgent."""

import json
from collections import Counter

from langchain_core.tools import tool

from ..curves import fit_dose_response
from ..state import plate_manager


def _requested(variants: str) -> list[str]:
    """Empty string means every variant on the plate."""
    if not variants or not variants.strip():
        return plate_manager.variants
    asked = [v.strip() for v in variants.split(",") if v.strip()]
    return [v for v in asked if v in plate_manager.variants]


def _ensure_fits(names: list[str]) -> dict[str, str]:
    """Fit any variants not already cached. Returns name -> error message."""
    errors: dict[str, str] = {}
    for name in names:
        if name in plate_manager.fits:
            continue
        conc, signal = plate_manager.series_for(name)
        try:
            plate_manager.fits[name] = fit_dose_response(conc, signal)
        except Exception as exc:
            errors[name] = str(exc)
    return errors


@tool
def tool_fit_curves(variants: str = "") -> str:
    """Fit dose-response curves and run QC on them.

    Args:
        variants: comma-separated variant names, or empty for all variants.

    Returns a Markdown table of KD, R^2 and QC verdict per variant. KD is
    shown as "not reportable" when the QC verdict means the fitted value
    describes noise or an unobserved plateau rather than a measurement.
    """
    if not plate_manager.is_loaded:
        return "Error: no plate loaded. Load a plate export first."

    names = _requested(variants)
    if not names:
        return (
            f"Error: none of those variants are on this plate. "
            f"Available: {', '.join(plate_manager.variants)}"
        )

    errors = _ensure_fits(names)

    rows = ["| Variant | KD | R² | Verdict |", "|---|---|---|---|"]
    for name in names:
        if name in errors:
            rows.append(f"| {name} | — | — | fit failed: {errors[name]} |")
            continue
        fit = plate_manager.fits[name]
        verdict = "PASS" if fit.is_reliable else ", ".join(fit.flags)
        rows.append(
            f"| {name} | {fit.format_kd()} | {fit.r_squared:.3f} | {verdict} |"
        )

    reliable = sum(
        1 for n in names if n in plate_manager.fits and plate_manager.fits[n].is_reliable
    )
    rows.append("")
    rows.append(f"{reliable} of {len(names)} curves passed QC.")
    return "\n".join(rows)


@tool
def tool_explain_verdict(variant: str) -> str:
    """Explain why a variant was flagged, in full.

    Use this when the user asks why a result was rejected or what a flag
    means. Returns the reasoning recorded for each flag on that variant.
    """
    if not plate_manager.is_loaded:
        return "Error: no plate loaded."

    variant = variant.strip()
    if variant not in plate_manager.variants:
        return (
            f"Error: '{variant}' is not on this plate. "
            f"Available: {', '.join(plate_manager.variants)}"
        )

    if errors := _ensure_fits([variant]):
        return f"{variant}: curve could not be fitted — {errors[variant]}"

    fit = plate_manager.fits[variant]
    if fit.is_reliable:
        return (
            f"{variant} passed QC with no flags. "
            f"KD = {fit.format_kd()}, R² = {fit.r_squared:.3f}, "
            f"fitted over {fit.n_points} concentrations."
        )

    lines = [f"**{variant}** — {len(fit.flags)} QC flag(s):", ""]
    for name in fit.flags:
        lines.append(f"- **{name}**: {fit.reasons[name]}")
    lines.append("")
    lines.append(
        f"Reported KD: {fit.format_kd()} "
        f"(raw fitted value {fit.ec50:.4g}, R² = {fit.r_squared:.3f})."
    )
    return "\n".join(lines)


@tool
def tool_qc_summary() -> str:
    """Summarise QC across the whole plate: how many passed, and why the rest failed."""
    if not plate_manager.is_loaded:
        return "Error: no plate loaded."

    names = plate_manager.variants
    errors = _ensure_fits(names)
    fitted = [n for n in names if n in plate_manager.fits]

    passed = [n for n in fitted if plate_manager.fits[n].is_reliable]
    flag_counts = Counter(
        flag for n in fitted for flag in plate_manager.fits[n].flags
    )

    lines = [
        f"**{len(passed)} of {len(names)} variants passed QC.**",
        "",
    ]
    if passed:
        lines.append(f"Passed: {', '.join(passed)}")
        lines.append("")
    if flag_counts:
        lines.append("Flags raised:")
        for flag, count in flag_counts.most_common():
            affected = [n for n in fitted if flag in plate_manager.fits[n].flags]
            lines.append(f"- **{flag}** ({count}): {', '.join(affected)}")
    if errors:
        lines.append("")
        lines.append(f"Could not fit: {', '.join(errors)}")
    return "\n".join(lines)


@tool
def tool_rank_binders(top_n: int = 5, include_flagged: bool = False) -> str:
    """Rank variants by binding affinity, tightest first.

    Args:
        top_n: how many to return.
        include_flagged: if False (default) only QC-passing curves are
            ranked, since a KD from a failed curve is not comparable.
    """
    if not plate_manager.is_loaded:
        return "Error: no plate loaded."

    _ensure_fits(plate_manager.variants)

    candidates = []
    for name, fit in plate_manager.fits.items():
        if fit.reportable_kd is None:
            continue
        if not include_flagged and not fit.is_reliable:
            continue
        candidates.append((name, fit))

    if not candidates:
        return (
            "No variants have a reportable KD. Either nothing passed QC, or "
            "the curves that fit were flagged as unmeasurable."
        )

    candidates.sort(key=lambda pair: pair[1].reportable_kd)
    shown = candidates[:top_n]

    rows = ["| Rank | Variant | KD | R² | Verdict |", "|---|---|---|---|---|"]
    for i, (name, fit) in enumerate(shown, start=1):
        verdict = "PASS" if fit.is_reliable else ", ".join(fit.flags)
        rows.append(
            f"| {i} | {name} | {fit.format_kd()} | {fit.r_squared:.3f} | {verdict} |"
        )

    excluded = len(plate_manager.variants) - len(candidates)
    if excluded > 0:
        rows.append("")
        rows.append(
            f"{excluded} variant(s) excluded — no reportable KD"
            + ("" if include_flagged else " or failed QC")
            + "."
        )
    return "\n".join(rows)


assay_tools = [
    tool_fit_curves,
    tool_explain_verdict,
    tool_qc_summary,
    tool_rank_binders,
]

"""Ingestion tools — owned by the IngestAgent."""

import json
import os

from langchain_core.tools import tool

from ..plates import detect_layout, load_tidy
from ..state import plate_manager


@tool
def tool_inspect_plate(path: str) -> str:
    """Inspect a plate-reader export and report its structure without loading it.

    Returns JSON describing the detected separator, how many preamble and
    footer lines surround the data block, the concentrations found in the
    header row, the plate ID, and any notes worth surfacing to the user.
    Always call this before `tool_load_plate`.
    """
    path = path.strip().strip("'\"")
    if not os.path.exists(path):
        return json.dumps({"error": f"file not found: {path}"})
    try:
        layout = detect_layout(path)
    except Exception as exc:
        return json.dumps({"error": f"could not detect plate layout: {exc}"})
    return json.dumps(layout.as_dict())


@tool
def tool_load_plate(path: str) -> str:
    """Load the tabular block of a plate export into memory as tidy data.

    Detects the layout, drops preamble and footer, and reshapes the wide
    grid into one row per variant/concentration measurement. Replaces any
    previously loaded plate and clears cached curve fits.
    """
    path = path.strip().strip("'\"")
    if not os.path.exists(path):
        return json.dumps({"error": f"file not found: {path}"})

    try:
        layout = detect_layout(path)
        tidy = load_tidy(path, layout)
    except Exception as exc:
        return json.dumps({"error": f"could not load plate: {exc}"})

    if tidy.empty:
        return json.dumps({"error": "no usable measurements after parsing"})

    plate_manager.set_plate(tidy, source_path=path, plate_id=layout.plate_id)

    return json.dumps(
        {
            "plate_id": layout.plate_id,
            "variants": plate_manager.variants,
            "n_variants": len(plate_manager.variants),
            "n_concentrations": int(tidy["concentration"].nunique()),
            "n_measurements": int(len(tidy)),
            "concentration_range": [
                float(tidy["concentration"].min()),
                float(tidy["concentration"].max()),
            ],
            "skipped_preamble_lines": layout.skiprows,
            "skipped_footer_lines": layout.skipfooter,
            "notes": layout.notes,
        }
    )


@tool
def tool_plate_status() -> str:
    """Report what plate is currently loaded, if any."""
    if not plate_manager.is_loaded:
        return json.dumps({"loaded": False})
    return json.dumps(
        {
            "loaded": True,
            "plate_id": plate_manager.plate_id,
            "source": plate_manager.source_path,
            "variants": plate_manager.variants,
            "n_measurements": int(len(plate_manager.df)),
            "curves_fitted": sorted(plate_manager.fits),
        }
    )


ingest_tools = [tool_inspect_plate, tool_load_plate, tool_plate_status]

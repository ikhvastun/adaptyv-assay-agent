"""Structure detection for plate-reader exports.

Instrument exports are rarely clean CSV. They carry a metadata preamble,
sometimes a footer, and the concentration values may live in the header
row rather than a column. This module locates the tabular block so the
rest of the pipeline can assume tidy data.
"""

import csv
import io
import re
from dataclasses import dataclass, field

import pandas as pd

CANDIDATE_SEPS = [",", "\t", ";", "|"]
SEP_NAMES = {",": "comma", "\t": "tab", ";": "semicolon", "|": "pipe"}


@dataclass
class PlateLayout:
    sep: str
    skiprows: int
    skipfooter: int
    n_columns: int
    header_line: str
    encoding: str
    total_lines: int
    concentrations: list[float] | None = None
    plate_id: str | None = None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "detected_sep": SEP_NAMES.get(self.sep, self.sep),
            "encoding": self.encoding,
            "skiprows": self.skiprows,
            "skipfooter": self.skipfooter,
            "n_columns": self.n_columns,
            "total_lines": self.total_lines,
            "header_line": self.header_line,
            "concentrations": self.concentrations,
            "plate_id": self.plate_id,
            "notes": self.notes,
        }


def _count_fields(line: str, sep: str) -> int:
    if not line.strip():
        return 0
    try:
        return len(next(csv.reader(io.StringIO(line), delimiter=sep)))
    except (csv.Error, StopIteration):
        return len(line.rstrip("\r\n").split(sep))


def _sniff_encoding(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as fh:
            fh.read(8192)
        return "utf-8"
    except UnicodeDecodeError:
        return "latin1"


def _longest_block(lines: list[str]) -> tuple[str | None, int, int, int]:
    """Return (sep, start, end, n_columns) for the longest consistent run."""
    best = (None, 0, 0, 0)
    for sep in CANDIDATE_SEPS:
        counts = [_count_fields(ln, sep) for ln in lines]
        i = 0
        while i < len(counts):
            if counts[i] < 3:  # need at least variant + 2 concentrations
                i += 1
                continue
            j = i
            while j < len(counts) and counts[j] == counts[i]:
                j += 1
            if (j - i) > (best[2] - best[1]):
                best = (sep, i, j, counts[i])
            i = j
    return best


def _parse_concentrations(header_fields: list[str]) -> list[float] | None:
    """Header is `label, c1, c2, ...` when concentrations are column names."""
    values = []
    for field_ in header_fields[1:]:
        try:
            values.append(float(field_.strip()))
        except ValueError:
            return None
    return values or None


def detect_layout(path: str) -> PlateLayout:
    encoding = _sniff_encoding(path)
    with open(path, encoding=encoding, errors="replace") as fh:
        lines = fh.readlines()

    sep, start, end, n_cols = _longest_block(lines)
    notes: list[str] = []

    if sep is None:
        raise ValueError(
            "no tabular block found — the file does not look like a plate export"
        )

    if start > 0:
        notes.append(f"{start} preamble line(s) before the data block")
    skipfooter = len(lines) - end
    if skipfooter > 0:
        notes.append(f"{skipfooter} footer line(s) after the data block")

    header_line = lines[start].rstrip("\r\n")
    header_fields = next(csv.reader(io.StringIO(header_line), delimiter=sep))
    concentrations = _parse_concentrations(header_fields)
    if concentrations:
        notes.append(
            f"header row holds {len(concentrations)} concentrations "
            f"({max(concentrations):g} down to {min(concentrations):g})"
        )
    else:
        notes.append("header row is not numeric; expected concentrations as columns")

    plate_id = None
    for line in lines[:start]:
        match = re.search(r"plate\s*id\s*:\s*(\S+)", line, re.IGNORECASE)
        if match:
            plate_id = match.group(1)
            break

    if any("synthetic" in ln.lower() for ln in lines[:start]):
        notes.append("preamble declares this file as synthetic demo data")

    return PlateLayout(
        sep=sep,
        skiprows=start,
        skipfooter=skipfooter,
        n_columns=n_cols,
        header_line=header_line,
        encoding=encoding,
        total_lines=len(lines),
        concentrations=concentrations,
        plate_id=plate_id,
        notes=notes,
    )


def load_tidy(path: str, layout: PlateLayout) -> pd.DataFrame:
    """Read the detected block and melt wide -> tidy.

    Returns columns: variant, concentration, signal.
    """
    read_kwargs = {
        "sep": layout.sep,
        "skiprows": layout.skiprows,
        "encoding": layout.encoding,
    }
    if layout.skipfooter:
        read_kwargs["skipfooter"] = layout.skipfooter
        read_kwargs["engine"] = "python"

    wide = pd.read_csv(path, **read_kwargs)
    label_col = wide.columns[0]

    tidy = wide.melt(
        id_vars=[label_col], var_name="concentration", value_name="signal"
    ).rename(columns={label_col: "variant"})

    tidy["concentration"] = pd.to_numeric(tidy["concentration"], errors="coerce")
    tidy["signal"] = pd.to_numeric(tidy["signal"], errors="coerce")
    tidy["variant"] = tidy["variant"].astype(str).str.strip()

    dropped = int(tidy[["concentration", "signal"]].isna().any(axis=1).sum())
    tidy = tidy.dropna(subset=["concentration", "signal"]).reset_index(drop=True)
    if dropped:
        layout.notes.append(f"dropped {dropped} non-numeric cell(s) while tidying")

    return tidy

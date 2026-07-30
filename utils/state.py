"""Module-level singletons shared by tools, agents, and the UI.

The plate is held in tidy form (one row per variant/concentration
measurement) because every downstream operation — fitting per variant,
filtering, plotting — is a groupby rather than a column slice.

Fitted curves are cached on the manager rather than recomputed per tool
call, so that `explain this flag` can answer from the same fit the user
was just shown instead of silently re-fitting and possibly disagreeing
with itself.
"""

import pandas as pd

from .curves import CurveFit

# Drawing tools write here; the app reads it after an agent turn.
shared_state: dict = {"plot_paths": []}


def reset_plots() -> None:
    shared_state["plot_paths"] = []


def record_plot(path: str) -> None:
    shared_state["plot_paths"].append(path)


class PlateManager:
    """Holds the loaded plate and any curve fits computed from it."""

    def __init__(self):
        self.df = pd.DataFrame(columns=["variant", "concentration", "signal"])
        self.source_path: str | None = None
        self.plate_id: str | None = None
        self.fits: dict[str, CurveFit] = {}

    @property
    def is_loaded(self) -> bool:
        return not self.df.empty

    @property
    def variants(self) -> list[str]:
        if self.df.empty:
            return []
        return sorted(self.df["variant"].unique().tolist())

    def set_plate(self, df: pd.DataFrame, source_path=None, plate_id=None) -> None:
        expected = {"variant", "concentration", "signal"}
        missing = expected - set(df.columns)
        if missing:
            raise ValueError(f"tidy plate is missing columns: {sorted(missing)}")
        self.df = df.reset_index(drop=True)
        self.source_path = source_path
        self.plate_id = plate_id
        self.fits = {}  # stale the moment the data changes

    def series_for(self, variant: str):
        """Return (concentrations, signals) sorted ascending by concentration."""
        sub = self.df[self.df["variant"] == variant].sort_values("concentration")
        return sub["concentration"].to_numpy(), sub["signal"].to_numpy()

    def clear(self) -> None:
        self.__init__()


plate_manager = PlateManager()

"""Composition search interface."""

from collections.abc import Mapping

import pandas as pd

from steelselect.schema import CompositionRange

DEFAULT_MAX_RESULTS = 10
DISPLAY_COLUMNS = [
    "name",
    "cluster_label",
    "C",
    "Mn",
    "Si",
    "Cr",
    "Ni",
    "Mo",
    "yield_strength_mpa",
    "tensile_strength_mpa",
    "ductility_percent",
]


def search_compositions(
    data: pd.DataFrame,
    target_strengths_mpa: Mapping[str, float],
    composition_ranges: Mapping[str, CompositionRange] | None = None,
    max_results: int = DEFAULT_MAX_RESULTS,
) -> pd.DataFrame:
    """Return historical rows meeting minimum strength targets and composition ranges.

    `target_strengths_mpa` gives a minimum value per strength column (e.g.
    `{"yield_strength_mpa": 500}`); rows below any target are dropped.
    `composition_ranges` gives an inclusive [min, max] per element column
    (e.g. `{"C": (0.0, 0.3)}` to cap carbon). Results are sorted by ascending
    carbon content, so the lowest-carbon qualifying grade is listed first.
    """
    candidates = data
    for strength_column, minimum_value in target_strengths_mpa.items():
        candidates = candidates[candidates[strength_column] >= minimum_value]

    for element, (lower, upper) in (composition_ranges or {}).items():
        candidates = candidates[candidates[element].between(lower, upper)]

    candidates = candidates.sort_values("C", ascending=True).head(max_results)
    return candidates[DISPLAY_COLUMNS].reset_index(drop=True)

"""Checks on how well the training data covers an input."""

import pandas as pd

from steelselect.ml.data import PROCESSING_TYPE_COLUMN, PROCESSING_TYPE_DISPLAY_NAMES

MIN_SI_REPORTED_FRACTION = 0.05


def silicon_coverage_warning(data: pd.DataFrame, silicon: float, processing_type: str) -> str | None:
    """Warn when Si > 0 but almost no training rows of this route have Si > 0.

    `data` is the training data with its `processing_type` column. Returns None
    when no warning applies, including for a route with no rows at all.
    """
    route = data[data[PROCESSING_TYPE_COLUMN] == processing_type]
    total = len(route)
    with_silicon = int((route["Si"] > 0).sum())
    if silicon <= 0 or total == 0 or with_silicon >= MIN_SI_REPORTED_FRACTION * total:
        return None
    return (
        f"Si = {silicon:g} wt%: only {with_silicon} of {total} "
        f"'{PROCESSING_TYPE_DISPLAY_NAMES[processing_type]}' training rows have Si above 0, "
        "so this prediction is unreliable and likely too high or distorted."
    )

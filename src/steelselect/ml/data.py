"""Data loading interfaces for SteelSelect."""

from pathlib import Path

import pandas as pd

NIMS_SOURCE = "NIMS"
SOURCE_COLUMN = "source"


def load_composition_data(path: Path) -> pd.DataFrame:
    """Load composition and strength records from a project data file.

    TODO: Define the supported file formats and dataset schema before loading.
    """
    raise NotImplementedError("TODO: implement composition data loading")


def filter_nims_source(data: pd.DataFrame) -> pd.DataFrame:
    """Return only the rows sourced from NIMS, leaving `data` unmodified."""
    return data[data[SOURCE_COLUMN] == NIMS_SOURCE].reset_index(drop=True)

"""Data loading interfaces for SteelSelect."""

from pathlib import Path

import pandas as pd


def load_composition_data(path: Path) -> pd.DataFrame:
    """Load composition and strength records from a project data file.

    TODO: Define the supported file formats and dataset schema before loading.
    """
    raise NotImplementedError("TODO: implement composition data loading")

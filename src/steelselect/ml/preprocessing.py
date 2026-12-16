"""Preprocessing interfaces for composition and strength data."""

import pandas as pd


def preprocess_composition_data(data: pd.DataFrame) -> pd.DataFrame:
    """Prepare a composition dataset for model training or inference.

    TODO: Establish the preprocessing pipeline when the data schema is known.
    """
    raise NotImplementedError("TODO: implement data preprocessing")

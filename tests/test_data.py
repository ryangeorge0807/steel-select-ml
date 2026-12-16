"""Tests for source filtering of raw composition records."""

import pandas as pd

from steelselect.ml.data import filter_nims_source


def test_filter_nims_source_keeps_only_nims_rows() -> None:
    """Non-NIMS rows (e.g. EMK_spec, Kaggle) must be excluded."""
    data = pd.DataFrame(
        {
            "heat_id": ["EMK_0", "NIMS_0", "NIMS_1", "KG_CS_0"],
            "source": ["EMK_spec", "NIMS", "NIMS", "Kaggle_Carbon_Steel"],
            "C": [0.4, 0.35, 0.36, 0.08],
        }
    )

    filtered = filter_nims_source(data)

    assert filtered["source"].tolist() == ["NIMS", "NIMS"]
    assert filtered["heat_id"].tolist() == ["NIMS_0", "NIMS_1"]


def test_filter_nims_source_does_not_mutate_input() -> None:
    """The filter must not modify the caller's DataFrame in place."""
    data = pd.DataFrame(
        {
            "heat_id": ["NIMS_0", "EMK_0"],
            "source": ["NIMS", "EMK_spec"],
        }
    )
    original = data.copy()

    filter_nims_source(data)

    pd.testing.assert_frame_equal(data, original)


def test_filter_nims_source_resets_index() -> None:
    """Filtered rows should be re-indexed from zero regardless of source order."""
    data = pd.DataFrame(
        {
            "heat_id": ["EMK_0", "NIMS_0", "EMK_1", "NIMS_1"],
            "source": ["EMK_spec", "NIMS", "EMK_spec", "NIMS"],
        }
    )

    filtered = filter_nims_source(data)

    assert filtered.index.tolist() == [0, 1]

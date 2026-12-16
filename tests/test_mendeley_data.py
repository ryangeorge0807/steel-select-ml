"""Tests for Mendeley steel database loading and family filtering."""

from pathlib import Path

import pandas as pd

from steelselect.ml.data import filter_plain_carbon_or_low_alloy, load_mendeley_steel_database


def _raw_mendeley_frame() -> pd.DataFrame:
    """Two rows shaped like the real Mendeley workbook, including spacer columns."""
    return pd.DataFrame(
        {
            "Entry": [1, 2],
            "Name": ["Plain carbon grade", "Stainless grade"],
            "Processing condition": ["Normalized", "Annealed"],
            "Unnamed: 3": [None, None],
            "Cluster Number (0 to 11)": [1, 2],
            "Unnamed: 5": [None, None],
            "Al": [0.0, 0.0],
            "Cu": [0.0, 0.0],
            "Mn": [0.8, 1.0],
            "N": [0.0, 0.0],
            "Ni": [0.0, 10.0],
            "Ti": [0.0, 0.0],
            "S": [0.04, 0.03],
            "Fe": [98.9, 70.0],
            "Zr": [0.0, 0.0],
            "P": [0.035, 0.03],
            "Si": [0.25, 1.0],
            "V": [0.0, 0.0],
            "Mo": [0.0, 0.0],
            "Co": [0.0, 0.0],
            "C": [0.4, 0.08],
            "Nb": [0.0, 0.0],
            "B": [0.0, 0.0],
            "Cr": [0.0, 19.0],
            "Unnamed: 24": [None, None],
            "(Ultimate) Tensile strength (MPa)": [700, 600],
            "Yield strength (MPa)": [450, 300],
            "Ductility (%)": [20, 40],
            "Unnamed: 28": [None, None],
            # Deliberately different from "Cluster Number (0 to 11)" above so
            # a test can prove the correct column is kept and this duplicate
            # is dropped, rather than passing even if the wrong one were used.
            "Cluster Number": [9, 9],
            "Cluster label": ["Normalized", "Annealed"],
        }
    )


def test_load_mendeley_steel_database_renames_and_drops_spacer_columns(tmp_path: Path) -> None:
    raw = _raw_mendeley_frame()
    path = tmp_path / "steel.xlsx"
    raw.to_excel(path, sheet_name="Sheet1", index=False)

    data = load_mendeley_steel_database(path)

    assert list(data["name"]) == ["Plain carbon grade", "Stainless grade"]
    assert list(data["cluster_number"]) == [1, 2]
    assert list(data["yield_strength_mpa"]) == [450, 300]
    assert list(data["tensile_strength_mpa"]) == [700, 600]
    assert "Fe" in data.columns
    assert not any(str(c).startswith("Unnamed") for c in data.columns)
    assert "Cluster Number" not in data.columns


def test_filter_plain_carbon_or_low_alloy_keeps_carbon_and_low_alloy_excludes_stainless() -> None:
    data = pd.DataFrame(
        {
            "name": ["plain carbon", "low alloy", "stainless"],
            "C": [0.4, 0.4, 0.08],
            "Mn": [0.8, 0.8, 1.0],
            "Si": [0.25, 0.25, 1.0],
            "Cr": [0.0, 1.0, 19.0],
            "Ni": [0.0, 0.0, 10.0],
            "Mo": [0.0, 0.2, 0.0],
            "V": [0.0, 0.0, 0.0],
            "Nb": [0.0, 0.0, 0.0],
            "Ti": [0.0, 0.0, 0.0],
            "Co": [0.0, 0.0, 0.0],
            "B": [0.0, 0.0, 0.0],
            "Zr": [0.0, 0.0, 0.0],
        }
    )

    filtered = filter_plain_carbon_or_low_alloy(data)

    assert set(filtered["name"]) == {"plain carbon", "low alloy"}


def test_filter_plain_carbon_or_low_alloy_excludes_high_total_alloy_content() -> None:
    data = pd.DataFrame(
        {
            "name": ["maraging-like"],
            "C": [0.01],
            "Mn": [0.1],
            "Si": [0.1],
            "Cr": [0.0],
            "Ni": [18.5],
            "Mo": [4.8],
            "V": [0.0],
            "Nb": [0.0],
            "Ti": [0.0],
            "Co": [8.5],
            "B": [0.0],
            "Zr": [0.0],
        }
    )

    filtered = filter_plain_carbon_or_low_alloy(data)

    assert len(filtered) == 0

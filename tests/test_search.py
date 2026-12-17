"""Tests for the minimum-strength / maximum-carbon composition recommender."""

import pandas as pd

from steelselect.recommend.search import search_compositions


def _sample_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": ["Low C high strength", "High C high strength", "Low strength"],
            "cluster_label": ["Quenched & tempered", "Quenched & tempered", "Annealed"],
            "C": [0.25, 0.45, 0.10],
            "Mn": [0.8, 0.8, 0.5],
            "Si": [0.25, 0.25, 0.2],
            "Cr": [1.0, 1.0, 0.0],
            "Ni": [0.0, 0.0, 0.0],
            "Mo": [0.2, 0.2, 0.0],
            "yield_strength_mpa": [700.0, 750.0, 250.0],
            "tensile_strength_mpa": [850.0, 900.0, 400.0],
            "ductility_percent": [15.0, 12.0, 30.0],
        }
    )


def test_search_compositions_filters_by_minimum_strength_and_sorts_by_carbon() -> None:
    results = search_compositions(_sample_data(), target_strengths_mpa={"yield_strength_mpa": 500.0})

    assert list(results["name"]) == ["Low C high strength", "High C high strength"]
    assert results.loc[0, "C"] < results.loc[1, "C"]


def test_search_compositions_applies_a_maximum_carbon_cap() -> None:
    results = search_compositions(
        _sample_data(),
        target_strengths_mpa={"yield_strength_mpa": 500.0},
        composition_ranges={"C": (0.0, 0.3)},
    )

    assert list(results["name"]) == ["Low C high strength"]


def test_search_compositions_respects_max_results() -> None:
    results = search_compositions(_sample_data(), target_strengths_mpa={}, max_results=1)

    assert len(results) == 1

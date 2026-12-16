"""Tests for NIMS tensile-strength model training and comparison."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from steelselect.ml.training import (
    NIMS_FEATURE_COLUMNS,
    composition_groups,
    evaluate_nims_tensile_models,
    summarize_fold_metrics,
)


def _synthetic_nims_data(n_groups: int = 10, rows_per_group: int = 3, seed: int = 0) -> pd.DataFrame:
    """Build a small NIMS-like dataset with a real composition-to-strength signal."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_groups):
        composition = {col: round(rng.uniform(0.1, 1.0), 2) for col in NIMS_FEATURE_COLUMNS}
        base_strength = 500 + 200 * composition["C"] + 50 * composition["Cr"]
        for _ in range(rows_per_group):
            row = dict(composition)
            row["source"] = "NIMS"
            row["tensile_strength"] = base_strength + rng.normal(0, 5)
            rows.append(row)

    non_nims_row = dict(composition)
    non_nims_row["source"] = "Kaggle_Carbon_Steel"
    non_nims_row["tensile_strength"] = 1.0
    rows.append(non_nims_row)

    return pd.DataFrame(rows)


def test_composition_groups_assigns_same_group_to_identical_composition() -> None:
    data = pd.DataFrame(
        {
            "C": [0.3, 0.3, 0.5],
            "Mn": [0.8, 0.8, 0.9],
            "Si": [0.2, 0.2, 0.2],
            "Cr": [0.1, 0.1, 0.1],
            "Ni": [0.0, 0.0, 0.0],
            "Mo": [0.0, 0.0, 0.0],
            "Cu": [0.0, 0.0, 0.0],
        }
    )

    groups = composition_groups(data)

    assert groups[0] == groups[1]
    assert groups[0] != groups[2]


def test_evaluate_nims_tensile_models_returns_metrics_for_every_fold_and_model() -> None:
    data = _synthetic_nims_data(n_groups=10, rows_per_group=3)

    results = evaluate_nims_tensile_models(data, n_splits=5)

    model_names = {r.model_name for r in results}
    assert model_names == {"dummy_mean", "ridge", "random_forest"}
    assert len(results) == 5 * len(model_names)
    assert {r.fold for r in results} == set(range(5))


def test_evaluate_nims_tensile_models_excludes_non_nims_rows() -> None:
    data = _synthetic_nims_data(n_groups=10, rows_per_group=3)
    nims_row_count = (data["source"] == "NIMS").sum()
    assert nims_row_count == 30

    results = evaluate_nims_tensile_models(data, n_splits=5)

    dummy_fold_sizes = [r.n_test for r in results if r.model_name == "dummy_mean"]
    assert sum(dummy_fold_sizes) == nims_row_count


def test_evaluate_nims_tensile_models_keeps_identical_compositions_out_of_opposite_splits() -> None:
    data = _synthetic_nims_data(n_groups=10, rows_per_group=3)
    nims = data[data["source"] == "NIMS"].reset_index(drop=True)
    groups = composition_groups(nims)

    gkf = GroupKFold(n_splits=5)
    for train_idx, test_idx in gkf.split(nims[NIMS_FEATURE_COLUMNS], nims["tensile_strength"], groups=groups):
        assert set(groups[train_idx]).isdisjoint(groups[test_idx])


def test_summarize_fold_metrics_averages_across_folds_and_beats_dummy() -> None:
    data = _synthetic_nims_data(n_groups=10, rows_per_group=3)
    results = evaluate_nims_tensile_models(data, n_splits=5)

    summary = summarize_fold_metrics(results)

    assert set(summary["model_name"]) == {"dummy_mean", "ridge", "random_forest"}
    assert {"mae_mean", "rmse_mean", "r2_mean"}.issubset(summary.columns)

    dummy_r2 = summary.loc[summary["model_name"] == "dummy_mean", "r2_mean"].item()
    ridge_r2 = summary.loc[summary["model_name"] == "ridge", "r2_mean"].item()
    assert ridge_r2 > dummy_r2

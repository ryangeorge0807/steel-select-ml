"""Tests for Mendeley strength model training, evaluation, and persistence."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from steelselect.ml.data import MENDELEY_COMPOSITION_COLUMNS, add_processing_type_column
from steelselect.ml.prediction import load_mendeley_models, predict_mendeley_strength
from steelselect.ml.training import (
    MeanPerClusterBaseline,
    composition_groups,
    evaluate_mendeley_feature_sets,
    evaluate_mendeley_strength_models,
    save_mendeley_models,
    summarize_fold_metrics,
    train_mendeley_strength_model,
)


def _synthetic_mendeley_data(n_groups: int = 15, rows_per_group: int = 3, seed: int = 0) -> pd.DataFrame:
    """Small dataset with a real composition-to-strength signal plus cluster noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_groups):
        composition = {col: 0.0 for col in MENDELEY_COMPOSITION_COLUMNS}
        composition["C"] = round(rng.uniform(0.1, 0.8), 2)
        composition["Mn"] = round(rng.uniform(0.3, 1.5), 2)
        composition["Cr"] = round(rng.uniform(0.0, 1.5), 2)
        composition["Ni"] = round(rng.uniform(0.0, 1.5), 2)
        composition["Mo"] = round(rng.uniform(0.0, 0.3), 2)
        base_yield = 300 + 400 * composition["C"] + 50 * composition["Cr"]
        base_tensile = 450 + 500 * composition["C"] + 60 * composition["Cr"]
        for _ in range(rows_per_group):
            cluster = int(rng.integers(0, 12))
            row = dict(composition)
            row["cluster_number"] = cluster
            row["yield_strength_mpa"] = base_yield + cluster * 2 + rng.normal(0, 5)
            row["tensile_strength_mpa"] = base_tensile + cluster * 2 + rng.normal(0, 5)
            rows.append(row)
    return pd.DataFrame(rows)


def test_mean_per_cluster_baseline_predicts_training_mean_and_falls_back() -> None:
    X = pd.DataFrame({"cluster_number": [0, 0, 1, 1]})
    y = np.array([10.0, 20.0, 100.0, 200.0])
    model = MeanPerClusterBaseline()
    model.fit(X, y)

    predictions = model.predict(pd.DataFrame({"cluster_number": [0, 1, 2]}))

    assert predictions[0] == pytest.approx(15.0)
    assert predictions[1] == pytest.approx(150.0)
    assert predictions[2] == pytest.approx(y.mean())  # unseen cluster -> global mean


def test_evaluate_mendeley_strength_models_returns_metrics_for_every_fold_and_model() -> None:
    data = _synthetic_mendeley_data()

    results = evaluate_mendeley_strength_models(data, target_column="yield_strength_mpa", n_splits=5)

    model_names = {r.model_name for r in results}
    assert model_names == {"mean_per_cluster", "random_forest"}
    assert len(results) == 5 * len(model_names)


def test_random_forest_beats_mean_per_cluster_baseline_on_signal_data() -> None:
    data = _synthetic_mendeley_data()
    results = evaluate_mendeley_strength_models(data, target_column="yield_strength_mpa", n_splits=5)
    summary = summarize_fold_metrics(results)

    rf_r2 = summary.loc[summary["model_name"] == "random_forest", "r2_mean"].item()
    baseline_r2 = summary.loc[summary["model_name"] == "mean_per_cluster", "r2_mean"].item()

    assert rf_r2 > baseline_r2


def test_mendeley_composition_groups_keep_identical_compositions_out_of_opposite_splits() -> None:
    data = _synthetic_mendeley_data()
    groups = composition_groups(data, MENDELEY_COMPOSITION_COLUMNS)

    gkf = GroupKFold(n_splits=5)
    for train_idx, test_idx in gkf.split(data, data["yield_strength_mpa"], groups=groups):
        assert set(groups[train_idx]).isdisjoint(groups[test_idx])


def test_evaluate_mendeley_feature_sets_uses_the_same_folds_for_every_feature_set() -> None:
    data = _synthetic_mendeley_data()
    processing_texts = ["Annealed", "Normalized", "Oil Quenched, Temper", "Carburized, Temper"]
    data["processing_condition"] = [processing_texts[i % len(processing_texts)] for i in range(len(data))]
    data = add_processing_type_column(data)

    results = evaluate_mendeley_feature_sets(data, target_column="yield_strength_mpa", n_splits=5)

    feature_set_names = {r.model_name for r in results}
    assert feature_set_names == {"composition_only", "composition_cluster", "composition_processing_type"}
    assert len(results) == 5 * len(feature_set_names)

    n_test_by_fold = {}
    for result in results:
        n_test_by_fold.setdefault(result.fold, set()).add(result.n_test)
    for n_test_values in n_test_by_fold.values():
        assert len(n_test_values) == 1  # same test-set size across feature sets for a given fold


def test_train_save_load_and_predict_round_trip(tmp_path: Path) -> None:
    data = _synthetic_mendeley_data()
    yield_model = train_mendeley_strength_model(data, "yield_strength_mpa")
    tensile_model = train_mendeley_strength_model(data, "tensile_strength_mpa")

    paths = save_mendeley_models(yield_model, tensile_model, models_dir=tmp_path)
    assert paths["yield_strength_mpa"].exists()
    assert paths["tensile_strength_mpa"].exists()

    models = load_mendeley_models(models_dir=tmp_path)
    composition = {col: 0.0 for col in MENDELEY_COMPOSITION_COLUMNS}
    composition["C"] = 0.4
    composition["Cr"] = 1.0

    prediction = predict_mendeley_strength(models, composition, cluster_number=0)

    assert prediction["is_placeholder"] is False
    assert prediction["yield_strength_mpa"] > 0
    assert prediction["tensile_strength_mpa"] > 0

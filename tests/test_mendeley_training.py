"""Tests for Mendeley strength model training, evaluation, and persistence."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from steelselect.ml.data import (
    MENDELEY_COMPOSITION_COLUMNS,
    MENDELEY_MODEL_ELEMENT_COLUMNS,
    PROCESSING_TYPE_CATEGORIES,
    add_processing_type_column,
)
from steelselect.ml.prediction import (
    load_mendeley_models,
    load_permutation_importance,
    predict_mendeley_strength,
)
from steelselect.ml.training import (
    MENDELEY_FEATURE_COLUMNS,
    MeanPerCategoryBaseline,
    YieldRatioModel,
    build_composition_grid,
    compare_yield_approaches,
    compute_permutation_importance,
    composition_groups,
    evaluate_mendeley_element_exclusion,
    evaluate_mendeley_feature_sets,
    evaluate_mendeley_strength_models,
    save_mendeley_models,
    save_permutation_importance,
    summarize_fold_metrics,
    train_mendeley_strength_model,
)


def _synthetic_mendeley_data(n_groups: int = 15, rows_per_group: int = 3, seed: int = 0) -> pd.DataFrame:
    """Small dataset with a real composition-to-strength signal plus category noise."""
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
            processing_type = PROCESSING_TYPE_CATEGORIES[cluster % len(PROCESSING_TYPE_CATEGORIES)]
            row = dict(composition)
            row["cluster_number"] = cluster
            row["processing_type"] = processing_type
            row["yield_strength_mpa"] = base_yield + cluster * 2 + rng.normal(0, 5)
            row["tensile_strength_mpa"] = base_tensile + cluster * 2 + rng.normal(0, 5)
            rows.append(row)
    return pd.DataFrame(rows)


def test_mean_per_category_baseline_predicts_training_mean_and_falls_back() -> None:
    X = pd.DataFrame({"processing_type": ["annealed", "annealed", "normalized", "normalized"]})
    y = np.array([10.0, 20.0, 100.0, 200.0])
    model = MeanPerCategoryBaseline()
    model.fit(X, y)

    predictions = model.predict(pd.DataFrame({"processing_type": ["annealed", "normalized", "carburized"]}))

    assert predictions[0] == pytest.approx(15.0)
    assert predictions[1] == pytest.approx(150.0)
    assert predictions[2] == pytest.approx(y.mean())  # unseen category -> global mean


def test_evaluate_mendeley_strength_models_returns_metrics_for_every_fold_and_model() -> None:
    data = _synthetic_mendeley_data()

    results = evaluate_mendeley_strength_models(data, target_column="yield_strength_mpa", n_splits=5)

    model_names = {r.model_name for r in results}
    assert model_names == {"mean_per_processing_type", "random_forest"}
    assert len(results) == 5 * len(model_names)


def test_random_forest_beats_mean_per_processing_type_baseline_on_signal_data() -> None:
    data = _synthetic_mendeley_data()
    results = evaluate_mendeley_strength_models(data, target_column="yield_strength_mpa", n_splits=5)
    summary = summarize_fold_metrics(results)

    rf_r2 = summary.loc[summary["model_name"] == "random_forest", "r2_mean"].item()
    baseline_r2 = summary.loc[summary["model_name"] == "mean_per_processing_type", "r2_mean"].item()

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


def test_compute_permutation_importance_returns_one_row_per_feature_sorted_descending() -> None:
    data = _synthetic_mendeley_data()

    importance = compute_permutation_importance(data, target_column="yield_strength_mpa", n_repeats=3)

    assert set(importance["feature"]) == set(MENDELEY_FEATURE_COLUMNS)
    assert list(importance["importance_mean"]) == sorted(importance["importance_mean"], reverse=True)
    # Carbon and Cr drive the synthetic signal; an element fixed at 0 for
    # every row (and so carrying no signal) should not outrank them.
    top_features = set(importance.head(2)["feature"])
    assert top_features & {"C", "Cr"}


def test_save_and_load_permutation_importance_round_trip(tmp_path: Path) -> None:
    data = _synthetic_mendeley_data()
    yield_importance = compute_permutation_importance(data, "yield_strength_mpa", n_repeats=3)
    tensile_importance = compute_permutation_importance(data, "tensile_strength_mpa", n_repeats=3)

    save_permutation_importance(yield_importance, tensile_importance, models_dir=tmp_path)
    loaded = load_permutation_importance(models_dir=tmp_path)

    assert set(loaded["yield_strength_mpa"]["feature"]) == set(MENDELEY_FEATURE_COLUMNS)
    assert set(loaded["tensile_strength_mpa"]["feature"]) == set(MENDELEY_FEATURE_COLUMNS)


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

    prediction = predict_mendeley_strength(models, composition, processing_type="annealed")

    assert prediction["is_placeholder"] is False
    assert prediction["yield_strength_mpa"] > 0
    assert prediction["tensile_strength_mpa"] > 0
    assert prediction["yield_strength_mpa"] <= prediction["tensile_strength_mpa"]


def test_yield_never_exceeds_tensile_even_when_training_rows_do() -> None:
    data = _synthetic_mendeley_data()
    data["yield_strength_mpa"] = data["tensile_strength_mpa"] * 1.3  # forces the clip
    model = train_mendeley_strength_model(data, "yield_strength_mpa")
    grid = build_composition_grid(data)

    assert isinstance(model, YieldRatioModel)
    assert np.all(model.predict(grid) <= model.tensile_model.predict(grid))


def test_compare_yield_approaches_reports_both_on_the_same_folds() -> None:
    results, violations = compare_yield_approaches(_synthetic_mendeley_data())

    names = {"separate_models", "ratio_times_tensile"}
    assert {r.model_name for r in results} == names
    assert len(results) == 5 * len(names)
    ratio_rows = violations[violations["model_name"] == "ratio_times_tensile"]
    assert (ratio_rows["percent_yield_above_tensile"] == 0).all()


@pytest.mark.parametrize("target", ["yield_strength_mpa", "tensile_strength_mpa"])
def test_element_exclusion_comparison_uses_the_same_folds(target: str) -> None:
    results = evaluate_mendeley_element_exclusion(_synthetic_mendeley_data(), target)

    folds = {
        name: [(r.fold, r.n_test) for r in results if r.model_name == name]
        for name in ("with_p_s", "without_p_s")
    }
    assert len(folds["with_p_s"]) == 5
    assert folds["with_p_s"] == folds["without_p_s"]


def test_p_and_s_do_not_affect_predictions(tmp_path: Path) -> None:
    data = _synthetic_mendeley_data()
    rng = np.random.default_rng(1)
    data["P"] = rng.uniform(0.0, 0.1, len(data))
    data["S"] = rng.uniform(0.0, 0.1, len(data))
    save_mendeley_models(
        train_mendeley_strength_model(data, "yield_strength_mpa"),
        train_mendeley_strength_model(data, "tensile_strength_mpa"),
        models_dir=tmp_path,
    )
    models = load_mendeley_models(models_dir=tmp_path)

    low = predict_mendeley_strength(models, {"C": 0.4, "P": 0.02, "S": 0.02}, "annealed")
    high = predict_mendeley_strength(models, {"C": 0.4, "P": 0.04, "S": 0.05}, "annealed")

    assert "P" not in MENDELEY_MODEL_ELEMENT_COLUMNS
    assert "S" not in MENDELEY_MODEL_ELEMENT_COLUMNS
    assert low == high


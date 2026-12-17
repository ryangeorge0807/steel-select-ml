"""Tests for the model metadata JSON."""

from pathlib import Path

import pytest

from steelselect.ml.data import MENDELEY_MODEL_ELEMENT_COLUMNS
from steelselect.ml.metadata import build_model_metadata, load_model_metadata, save_model_metadata
from steelselect.ml.training import (
    compute_permutation_importance,
    evaluate_mendeley_strength_models,
    summarize_fold_metrics,
)
from test_mendeley_training import _synthetic_mendeley_data

TARGETS = ["yield_strength_mpa", "tensile_strength_mpa"]


def test_model_metadata_round_trip(tmp_path: Path) -> None:
    data = _synthetic_mendeley_data()
    data = data[data["processing_type"] != "carburized"].reset_index(drop=True)
    results = {t: evaluate_mendeley_strength_models(data, t) for t in TARGETS}
    importances = {t: compute_permutation_importance(data, t, n_repeats=2) for t in TARGETS}

    metadata = build_model_metadata(data, results, importances, "source.xlsx")
    path = save_model_metadata(metadata, models_dir=tmp_path / "models")
    loaded = load_model_metadata(models_dir=tmp_path / "models")

    assert path.name == "metadata.json"
    assert loaded == metadata
    assert loaded["data_source"] == "source.xlsx"
    assert loaded["n_rows"] == len(data)
    assert loaded["n_unique_compositions"] == 15
    assert list(loaded["training_ranges"]) == MENDELEY_MODEL_ELEMENT_COLUMNS
    assert loaded["training_ranges"]["C"] == {"min": data["C"].min(), "max": data["C"].max()}
    assert "P" not in loaded["training_ranges"]
    assert "carburized" not in loaded["processing_types"]
    assert set(loaded["processing_types"]) == set(data["processing_type"])
    for target in TARGETS:
        summary = summarize_fold_metrics(results[target]).set_index("model_name")
        assert loaded["metrics"][target] == pytest.approx(summary.loc["random_forest"].to_dict())
        features = {row["feature"] for row in loaded["permutation_importance"][target]}
        assert features == set(MENDELEY_MODEL_ELEMENT_COLUMNS) | {"processing_type"}


def test_load_model_metadata_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model_metadata(models_dir=tmp_path)

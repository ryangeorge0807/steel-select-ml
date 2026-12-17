"""Build, save, and load the JSON metadata describing the Mendeley strength models."""

import json
from pathlib import Path

import pandas as pd

from steelselect.ml.data import (
    MENDELEY_COMPOSITION_COLUMNS,
    MENDELEY_MODEL_ELEMENT_COLUMNS,
    PROCESSING_TYPE_CATEGORIES,
    PROCESSING_TYPE_COLUMN,
)
from steelselect.ml.training import (
    MENDELEY_MODELS_DIR,
    FoldMetrics,
    composition_groups,
    summarize_fold_metrics,
)

MENDELEY_METADATA_FILENAME = "metadata.json"


def build_model_metadata(
    data: pd.DataFrame,
    fold_results: dict[str, list[FoldMetrics]],
    importances: dict[str, pd.DataFrame],
    data_source: str,
) -> dict:
    """Describe the training data and held-out performance of the models.

    `fold_results` and `importances` are keyed by target column and come from
    `evaluate_mendeley_strength_models` (only its random forest rows, i.e. the
    production model, are reported) and `compute_permutation_importance`.
    Unique compositions are counted over all reported elements, including P
    and S, matching the GroupKFold grouping.
    """
    present = set(data[PROCESSING_TYPE_COLUMN])
    metrics = {}
    for target, results in fold_results.items():
        summary = summarize_fold_metrics([r for r in results if r.model_name == "random_forest"])
        row = summary.drop(columns="model_name").iloc[0]
        metrics[target] = {name: float(value) for name, value in row.items()}

    return {
        "data_source": data_source,
        "n_rows": len(data),
        "n_unique_compositions": len(set(composition_groups(data, MENDELEY_COMPOSITION_COLUMNS))),
        "training_ranges": {
            element: {"min": float(data[element].min()), "max": float(data[element].max())}
            for element in MENDELEY_MODEL_ELEMENT_COLUMNS
        },
        "processing_types": [t for t in PROCESSING_TYPE_CATEGORIES if t in present],
        "metrics": metrics,
        "permutation_importance": {
            target: table[["feature", "importance_mean", "importance_std"]].to_dict("records")
            for target, table in importances.items()
        },
    }


def save_model_metadata(metadata: dict, models_dir: Path = MENDELEY_MODELS_DIR) -> Path:
    """Write `metadata` to `models_dir` as strict JSON (NaN is rejected)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / MENDELEY_METADATA_FILENAME
    path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    return path


def load_model_metadata(models_dir: Path = MENDELEY_MODELS_DIR) -> dict:
    """Load the model metadata written by `scripts/train_mendeley_models.py`."""
    return json.loads((models_dir / MENDELEY_METADATA_FILENAME).read_text(encoding="utf-8"))

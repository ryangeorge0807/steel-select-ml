"""Model training interface for steel strength prediction."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from steelselect.ml.data import (
    MENDELEY_COMPOSITION_COLUMNS,
    PROCESSING_TYPE_CATEGORIES,
    PROCESSING_TYPE_COLUMN,
    filter_nims_source,
)

NIMS_FEATURE_COLUMNS = ["C", "Mn", "Si", "Cr", "Ni", "Mo", "Cu"]
NIMS_TARGET_COLUMN = "tensile_strength"
N_GROUP_KFOLD_SPLITS = 5

NIMS_CANDIDATE_MODELS: dict[str, RegressorMixin] = {
    "dummy_mean": DummyRegressor(strategy="mean"),
    "ridge": Ridge(),
    "random_forest": RandomForestRegressor(random_state=0),
}


def train_strength_model(
    features: pd.DataFrame, targets: pd.DataFrame
) -> Pipeline:
    """Train and return a strength prediction pipeline.

    TODO: Select and validate a model after a suitable dataset is available.
    """
    raise NotImplementedError("TODO: implement strength model training")


@dataclass(frozen=True)
class FoldMetrics:
    """Regression metrics for one model on one GroupKFold split."""

    fold: int
    model_name: str
    n_test: int
    mae: float
    rmse: float
    r2: float


def composition_groups(
    data: pd.DataFrame, feature_columns: list[str] = NIMS_FEATURE_COLUMNS
) -> np.ndarray:
    """Assign a shared integer group id to rows with an identical composition."""
    return data.groupby(feature_columns, dropna=False).ngroup().to_numpy()


def evaluate_nims_tensile_models(
    data: pd.DataFrame,
    models: dict[str, RegressorMixin] | None = None,
    n_splits: int = N_GROUP_KFOLD_SPLITS,
) -> list[FoldMetrics]:
    """Compare candidate models predicting tensile_strength on NIMS rows only.

    Evaluation uses GroupKFold, grouping rows by identical composition so that
    rows sharing a composition never split across train and test. Models are
    evaluated with their library defaults; no hyperparameter tuning is done.
    """
    nims = filter_nims_source(data)
    models = models if models is not None else NIMS_CANDIDATE_MODELS

    X = nims[NIMS_FEATURE_COLUMNS].to_numpy()
    y = nims[NIMS_TARGET_COLUMN].to_numpy()
    groups = composition_groups(nims)

    gkf = GroupKFold(n_splits=n_splits)
    results: list[FoldMetrics] = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        for name, model in models.items():
            fitted = clone(model)
            fitted.fit(X_train, y_train)
            prediction = fitted.predict(X_test)

            results.append(
                FoldMetrics(
                    fold=fold,
                    model_name=name,
                    n_test=len(test_idx),
                    mae=mean_absolute_error(y_test, prediction),
                    rmse=mean_squared_error(y_test, prediction) ** 0.5,
                    r2=r2_score(y_test, prediction),
                )
            )

    return results


def summarize_fold_metrics(results: list[FoldMetrics]) -> pd.DataFrame:
    """Average per-fold metrics into a mean and standard deviation per model."""
    frame = pd.DataFrame(r.__dict__ for r in results)
    summary = frame.groupby("model_name")[["mae", "rmse", "r2"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


# --- Mendeley plain-carbon / low-alloy strength models -------------------

# `cluster_number` and its fixed 12 categories are kept only for the
# diagnostic feature-set comparison below (see MENDELEY_FEATURE_SET_CONFIGS)
# -- the production model and app use `processing_type` instead (see
# README "Feature-set comparison": a property-blind, keyword-derived
# processing_type matched or beat cluster_number with lower fold variance).
MENDELEY_CLUSTER_COLUMN = "cluster_number"
MENDELEY_CLUSTER_CATEGORIES = list(range(12))
MENDELEY_FEATURE_COLUMNS = MENDELEY_COMPOSITION_COLUMNS + [PROCESSING_TYPE_COLUMN]
MENDELEY_YIELD_TARGET_COLUMN = "yield_strength_mpa"
MENDELEY_TENSILE_TARGET_COLUMN = "tensile_strength_mpa"
MENDELEY_MODELS_DIR = Path("models")
MENDELEY_YIELD_IMPORTANCE_FILENAME = "mendeley_yield_strength_permutation_importance.csv"
MENDELEY_TENSILE_IMPORTANCE_FILENAME = "mendeley_tensile_strength_permutation_importance.csv"


class MeanPerCategoryBaseline(BaseEstimator, RegressorMixin):
    """Predict the training-set mean target value for a row's category.

    Falls back to the overall training mean for a category unseen in
    training. Generic over any categorical column; defaults to
    `processing_type`, the production model's categorical feature.
    """

    def __init__(self, category_column: str = PROCESSING_TYPE_COLUMN):
        self.category_column = category_column

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "MeanPerCategoryBaseline":
        targets = pd.Series(np.asarray(y), index=X.index)
        self.category_means_ = targets.groupby(X[self.category_column]).mean()
        self.global_mean_ = targets.mean()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (
            X[self.category_column]
            .map(self.category_means_)
            .fillna(self.global_mean_)
            .to_numpy()
        )


def build_mendeley_rf_pipeline() -> Pipeline:
    """Build an untuned random forest pipeline over composition + processing type.

    Composition columns pass through as-is; `processing_type` is one-hot
    encoded over its fixed set of 6 categories so the encoding is identical
    regardless of which types appear in a given fold.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("composition", "passthrough", MENDELEY_COMPOSITION_COLUMNS),
            (
                "processing_type",
                OneHotEncoder(
                    categories=[PROCESSING_TYPE_CATEGORIES], handle_unknown="ignore"
                ),
                [PROCESSING_TYPE_COLUMN],
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocessor),
            ("model", RandomForestRegressor(random_state=0)),
        ]
    )


def evaluate_mendeley_strength_models(
    data: pd.DataFrame,
    target_column: str,
    n_splits: int = N_GROUP_KFOLD_SPLITS,
) -> list[FoldMetrics]:
    """Compare a mean-per-processing-type baseline against a random forest.

    `data` must already have a `processing_type` column (see
    `steelselect.ml.data.add_processing_type_column`). Inputs are
    composition (all reported elements except Fe) plus `processing_type`
    treated as categorical. GroupKFold groups rows by identical composition
    so that rows sharing a composition never split across train and test.
    No hyperparameter tuning is performed.
    """
    X = data[MENDELEY_FEATURE_COLUMNS]
    y = data[target_column].to_numpy()
    groups = composition_groups(data, MENDELEY_COMPOSITION_COLUMNS)

    models: dict[str, BaseEstimator] = {
        "mean_per_processing_type": MeanPerCategoryBaseline(),
        "random_forest": build_mendeley_rf_pipeline(),
    }

    gkf = GroupKFold(n_splits=n_splits)
    results: list[FoldMetrics] = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        for name, model in models.items():
            fitted = clone(model)
            fitted.fit(X_train, y_train)
            prediction = fitted.predict(X_test)

            results.append(
                FoldMetrics(
                    fold=fold,
                    model_name=name,
                    n_test=len(test_idx),
                    mae=mean_absolute_error(y_test, prediction),
                    rmse=mean_squared_error(y_test, prediction) ** 0.5,
                    r2=r2_score(y_test, prediction),
                )
            )

    return results


# --- Feature-set comparison: composition alone vs. +cluster vs. +processing type ---

MENDELEY_FEATURE_SET_CONFIGS: dict[str, dict] = {
    "composition_only": {
        "columns": MENDELEY_COMPOSITION_COLUMNS,
        "categorical_column": None,
        "categories": None,
    },
    "composition_cluster": {
        "columns": MENDELEY_COMPOSITION_COLUMNS + [MENDELEY_CLUSTER_COLUMN],
        "categorical_column": MENDELEY_CLUSTER_COLUMN,
        "categories": MENDELEY_CLUSTER_CATEGORIES,
    },
    "composition_processing_type": {
        "columns": MENDELEY_COMPOSITION_COLUMNS + [PROCESSING_TYPE_COLUMN],
        "categorical_column": PROCESSING_TYPE_COLUMN,
        "categories": PROCESSING_TYPE_CATEGORIES,
    },
}


def _build_feature_set_pipeline(categorical_column: str | None, categories: list | None) -> Pipeline:
    """Build an untuned random forest pipeline over composition plus an optional categorical column."""
    transformers = [("composition", "passthrough", MENDELEY_COMPOSITION_COLUMNS)]
    if categorical_column is not None:
        transformers.append(
            (
                "categorical",
                OneHotEncoder(categories=[categories], handle_unknown="ignore"),
                [categorical_column],
            )
        )
    preprocessor = ColumnTransformer(transformers=transformers)
    return Pipeline([("preprocess", preprocessor), ("model", RandomForestRegressor(random_state=0))])


def evaluate_mendeley_feature_sets(
    data: pd.DataFrame,
    target_column: str,
    n_splits: int = N_GROUP_KFOLD_SPLITS,
) -> list[FoldMetrics]:
    """Compare composition-only, +cluster, and +processing-type feature sets.

    `data` must already have a `processing_type` column (see
    `steelselect.ml.data.add_processing_type_column`). The same GroupKFold
    fold assignment (grouped by identical composition) is reused for every
    feature set, so the comparison isolates the effect of the added
    categorical feature rather than differences in which rows land in which
    fold. No hyperparameter tuning is performed.
    """
    y = data[target_column].to_numpy()
    groups = composition_groups(data, MENDELEY_COMPOSITION_COLUMNS)
    folds = list(GroupKFold(n_splits=n_splits).split(data, y, groups=groups))

    results: list[FoldMetrics] = []
    for feature_set_name, config in MENDELEY_FEATURE_SET_CONFIGS.items():
        X = data[config["columns"]]
        for fold, (train_idx, test_idx) in enumerate(folds):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            model = _build_feature_set_pipeline(config["categorical_column"], config["categories"])
            model.fit(X_train, y_train)
            prediction = model.predict(X_test)

            results.append(
                FoldMetrics(
                    fold=fold,
                    model_name=feature_set_name,
                    n_test=len(test_idx),
                    mae=mean_absolute_error(y_test, prediction),
                    rmse=mean_squared_error(y_test, prediction) ** 0.5,
                    r2=r2_score(y_test, prediction),
                )
            )
    return results


def train_mendeley_strength_model(data: pd.DataFrame, target_column: str) -> Pipeline:
    """Fit a random forest pipeline on the full dataset for one target."""
    pipeline = build_mendeley_rf_pipeline()
    pipeline.fit(data[MENDELEY_FEATURE_COLUMNS], data[target_column].to_numpy())
    return pipeline


def save_mendeley_models(
    yield_model: Pipeline,
    tensile_model: Pipeline,
    models_dir: Path = MENDELEY_MODELS_DIR,
) -> dict[str, Path]:
    """Save the fitted yield and tensile pipelines as joblib files."""
    models_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "yield_strength_mpa": models_dir / "mendeley_yield_strength_rf.joblib",
        "tensile_strength_mpa": models_dir / "mendeley_tensile_strength_rf.joblib",
    }
    joblib.dump(yield_model, paths["yield_strength_mpa"])
    joblib.dump(tensile_model, paths["tensile_strength_mpa"])
    return paths


def compute_permutation_importance(
    data: pd.DataFrame,
    target_column: str,
    n_splits: int = N_GROUP_KFOLD_SPLITS,
    n_repeats: int = 10,
    random_state: int = 0,
) -> pd.DataFrame:
    """Permutation feature importance on held-out GroupKFold test folds.

    For each fold, fits the production pipeline (`build_mendeley_rf_pipeline`)
    on that fold's training rows only, then measures importance by shuffling
    each raw input column (one composition element, or `processing_type` as
    a single column rather than its one-hot levels) on the fold's held-out
    test rows and recording the drop in R2 -- never on training data, so the
    result reflects generalization rather than in-sample fit. Importances
    are averaged across folds. No hyperparameter tuning is performed.
    """
    X = data[MENDELEY_FEATURE_COLUMNS]
    y = data[target_column].to_numpy()
    groups = composition_groups(data, MENDELEY_COMPOSITION_COLUMNS)
    gkf = GroupKFold(n_splits=n_splits)

    per_fold_importances: list[pd.Series] = []
    for train_idx, test_idx in gkf.split(X, y, groups=groups):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        pipeline = build_mendeley_rf_pipeline()
        pipeline.fit(X_train, y_train)

        result = permutation_importance(
            pipeline, X_test, y_test, n_repeats=n_repeats, random_state=random_state, scoring="r2"
        )
        per_fold_importances.append(pd.Series(result.importances_mean, index=MENDELEY_FEATURE_COLUMNS))

    importances = pd.concat(per_fold_importances, axis=1)
    return (
        pd.DataFrame(
            {
                "feature": importances.index,
                "importance_mean": importances.mean(axis=1).to_numpy(),
                "importance_std": importances.std(axis=1).to_numpy(),
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def save_permutation_importance(
    yield_importance: pd.DataFrame,
    tensile_importance: pd.DataFrame,
    models_dir: Path = MENDELEY_MODELS_DIR,
) -> dict[str, Path]:
    """Save the yield and tensile permutation-importance tables as CSVs."""
    models_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "yield_strength_mpa": models_dir / MENDELEY_YIELD_IMPORTANCE_FILENAME,
        "tensile_strength_mpa": models_dir / MENDELEY_TENSILE_IMPORTANCE_FILENAME,
    }
    yield_importance.to_csv(paths["yield_strength_mpa"], index=False)
    tensile_importance.to_csv(paths["tensile_strength_mpa"], index=False)
    return paths

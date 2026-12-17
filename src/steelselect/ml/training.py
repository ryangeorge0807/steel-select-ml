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
    MENDELEY_MODEL_ELEMENT_COLUMNS,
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
MENDELEY_FEATURE_COLUMNS = MENDELEY_MODEL_ELEMENT_COLUMNS + [PROCESSING_TYPE_COLUMN]
MENDELEY_YIELD_TARGET_COLUMN = "yield_strength_mpa"
MENDELEY_TENSILE_TARGET_COLUMN = "tensile_strength_mpa"
MENDELEY_MODELS_DIR = Path("models")
MENDELEY_YIELD_RATIO_MODEL_FILENAME = "mendeley_yield_ratio_rf.joblib"
MENDELEY_TENSILE_MODEL_FILENAME = "mendeley_tensile_strength_rf.joblib"
# Elements the app pre-fills with the training median; all others default to 0.
MENDELEY_PRIMARY_ELEMENTS = ["C", "Mn", "Si", "Cr", "Ni", "Mo"]
GRID_CARBON_PERCENT = np.round(np.arange(0.10, 1.0001, 0.05), 2)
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


def build_mendeley_rf_pipeline(
    composition_columns: list[str] = MENDELEY_MODEL_ELEMENT_COLUMNS,
) -> Pipeline:
    """Build an untuned random forest pipeline over composition + processing type.

    `composition_columns` pass through as-is; `processing_type` is one-hot
    encoded over its fixed set of 6 categories so the encoding is identical
    regardless of which types appear in a given fold.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("composition", "passthrough", composition_columns),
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


class YieldRatioModel(RegressorMixin, BaseEstimator):
    """Predict yield strength as (yield / tensile ratio) x tensile strength.

    The predicted ratio is clipped to at most 1, so predicted yield can never
    exceed the predicted tensile strength of `tensile_model`.
    """

    def __init__(self, ratio_model: Pipeline | None = None, tensile_model: Pipeline | None = None):
        self.ratio_model = ratio_model
        self.tensile_model = tensile_model

    def fit(self, X: pd.DataFrame, y_yield: np.ndarray, y_tensile: np.ndarray) -> "YieldRatioModel":
        ratio = np.asarray(y_yield, dtype=float) / np.asarray(y_tensile, dtype=float)
        self.ratio_model = build_mendeley_rf_pipeline().fit(X, ratio)
        self.tensile_model = build_mendeley_rf_pipeline().fit(X, np.asarray(y_tensile))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        ratio = np.minimum(self.ratio_model.predict(X), 1.0)
        return ratio * self.tensile_model.predict(X)


def _fit_target_model(data: pd.DataFrame, target_column: str) -> Pipeline | YieldRatioModel:
    """Fit the production model for one target on the given rows."""
    X = data[MENDELEY_FEATURE_COLUMNS]
    if target_column == MENDELEY_YIELD_TARGET_COLUMN:
        return YieldRatioModel().fit(
            X,
            data[MENDELEY_YIELD_TARGET_COLUMN].to_numpy(),
            data[MENDELEY_TENSILE_TARGET_COLUMN].to_numpy(),
        )
    return build_mendeley_rf_pipeline().fit(X, data[target_column].to_numpy())


def percent_yield_above_tensile(yield_strength: np.ndarray, tensile_strength: np.ndarray) -> float:
    """Percentage of predictions where yield strength exceeds tensile strength."""
    return float(100.0 * np.mean(np.asarray(yield_strength) > np.asarray(tensile_strength)))


def compare_yield_approaches(
    data: pd.DataFrame, n_splits: int = N_GROUP_KFOLD_SPLITS
) -> tuple[list[FoldMetrics], pd.DataFrame]:
    """Compare a direct yield forest against ratio x tensile on the same folds.

    Returns held-out yield metrics for both approaches, plus one row per fold
    with the percentage of held-out predictions where yield > tensile. Both
    approaches share the same tensile model.
    """
    X = data[MENDELEY_FEATURE_COLUMNS]
    y_yield = data[MENDELEY_YIELD_TARGET_COLUMN].to_numpy()
    y_tensile = data[MENDELEY_TENSILE_TARGET_COLUMN].to_numpy()
    groups = composition_groups(data, MENDELEY_COMPOSITION_COLUMNS)

    results: list[FoldMetrics] = []
    violations: list[dict] = []
    folds = GroupKFold(n_splits=n_splits).split(X, y_yield, groups=groups)
    for fold, (train_idx, test_idx) in enumerate(folds):
        train, X_test = data.iloc[train_idx], X.iloc[test_idx]
        direct = build_mendeley_rf_pipeline().fit(X.iloc[train_idx], y_yield[train_idx])
        ratio = _fit_target_model(train, MENDELEY_YIELD_TARGET_COLUMN)
        tensile = ratio.tensile_model.predict(X_test)

        for name, model in {"separate_models": direct, "ratio_times_tensile": ratio}.items():
            prediction = model.predict(X_test)
            results.append(
                FoldMetrics(
                    fold=fold,
                    model_name=name,
                    n_test=len(test_idx),
                    mae=mean_absolute_error(y_yield[test_idx], prediction),
                    rmse=mean_squared_error(y_yield[test_idx], prediction) ** 0.5,
                    r2=r2_score(y_yield[test_idx], prediction),
                )
            )
            violations.append(
                {
                    "fold": fold,
                    "model_name": name,
                    "percent_yield_above_tensile": percent_yield_above_tensile(prediction, tensile),
                }
            )

    return results, pd.DataFrame(violations)


def build_composition_grid(data: pd.DataFrame) -> pd.DataFrame:
    """Grid of C 0.10-1.00 % (step 0.05) crossed with every processing type.

    Other elements are fixed at the app's input defaults: Mn, Si, Cr, Ni and
    Mo at their medians in `data`, every remaining element at 0.
    """
    base = {element: 0.0 for element in MENDELEY_MODEL_ELEMENT_COLUMNS}
    for element in MENDELEY_PRIMARY_ELEMENTS:
        base[element] = float(data[element].median())
    return pd.DataFrame(
        [
            {**base, "C": float(carbon), PROCESSING_TYPE_COLUMN: processing_type}
            for processing_type in PROCESSING_TYPE_CATEGORIES
            for carbon in GRID_CARBON_PERCENT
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
    composition (all reported elements except Fe, P and S) plus `processing_type`
    treated as categorical. GroupKFold groups rows by identical composition
    so that rows sharing a composition never split across train and test.
    No hyperparameter tuning is performed. For yield strength the random
    forest is the production `YieldRatioModel`, which also needs the tensile
    column.
    """
    X = data[MENDELEY_FEATURE_COLUMNS]
    y = data[target_column].to_numpy()
    groups = composition_groups(data, MENDELEY_COMPOSITION_COLUMNS)

    gkf = GroupKFold(n_splits=n_splits)
    results: list[FoldMetrics] = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        models = {
            "mean_per_processing_type": MeanPerCategoryBaseline().fit(X_train, y_train),
            "random_forest": _fit_target_model(data.iloc[train_idx], target_column),
        }
        for name, fitted in models.items():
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


def evaluate_mendeley_element_exclusion(
    data: pd.DataFrame,
    target_column: str,
    n_splits: int = N_GROUP_KFOLD_SPLITS,
) -> list[FoldMetrics]:
    """Compare the production forest with and without P and S as inputs.

    Both variants use the same folds, grouped by the full composition
    (including P and S). Yield uses the ratio x tensile model.
    """
    y = data[target_column].to_numpy()
    groups = composition_groups(data, MENDELEY_COMPOSITION_COLUMNS)
    folds = list(GroupKFold(n_splits=n_splits).split(data, y, groups=groups))
    variants = {
        "with_p_s": MENDELEY_COMPOSITION_COLUMNS,
        "without_p_s": MENDELEY_MODEL_ELEMENT_COLUMNS,
    }

    results: list[FoldMetrics] = []
    for name, columns in variants.items():
        X = data[columns + [PROCESSING_TYPE_COLUMN]]
        for fold, (train_idx, test_idx) in enumerate(folds):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            tensile_train = data[MENDELEY_TENSILE_TARGET_COLUMN].to_numpy()[train_idx]
            model = build_mendeley_rf_pipeline(columns).fit(X_train, tensile_train)
            if target_column == MENDELEY_YIELD_TARGET_COLUMN:
                ratio = build_mendeley_rf_pipeline(columns).fit(X_train, y[train_idx] / tensile_train)
                model = YieldRatioModel(ratio, model)
            prediction = model.predict(X_test)
            results.append(
                FoldMetrics(
                    fold=fold,
                    model_name=name,
                    n_test=len(test_idx),
                    mae=mean_absolute_error(y[test_idx], prediction),
                    rmse=mean_squared_error(y[test_idx], prediction) ** 0.5,
                    r2=r2_score(y[test_idx], prediction),
                )
            )
    return results


def train_mendeley_strength_model(
    data: pd.DataFrame, target_column: str
) -> Pipeline | YieldRatioModel:
    """Fit the production model on the full dataset for one target."""
    return _fit_target_model(data, target_column)


def save_mendeley_models(
    yield_model: YieldRatioModel,
    tensile_model: Pipeline,
    models_dir: Path = MENDELEY_MODELS_DIR,
) -> dict[str, Path]:
    """Save the yield/tensile ratio and tensile pipelines as joblib files.

    Only the ratio pipeline of `yield_model` is stored under the yield key;
    the loader recombines it with the saved tensile pipeline.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "yield_strength_mpa": models_dir / MENDELEY_YIELD_RATIO_MODEL_FILENAME,
        "tensile_strength_mpa": models_dir / MENDELEY_TENSILE_MODEL_FILENAME,
    }
    joblib.dump(yield_model.ratio_model, paths["yield_strength_mpa"])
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

    For each fold, fits the production model for `target_column`
    on that fold's training rows only, then measures importance by shuffling
    each raw input column (one model input element, or `processing_type` as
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
        X_test, y_test = X.iloc[test_idx], y[test_idx]

        pipeline = _fit_target_model(data.iloc[train_idx], target_column)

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

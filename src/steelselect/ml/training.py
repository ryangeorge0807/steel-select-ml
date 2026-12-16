"""Model training interface for steel strength prediction."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from steelselect.ml.data import filter_nims_source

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

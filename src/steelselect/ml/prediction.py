"""Strength prediction interface and development placeholder."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from steelselect.ml.data import MENDELEY_MODEL_ELEMENT_COLUMNS, PROCESSING_TYPE_COLUMN
from steelselect.ml.training import (
    MENDELEY_MODELS_DIR,
    MENDELEY_TENSILE_IMPORTANCE_FILENAME,
    MENDELEY_TENSILE_MODEL_FILENAME,
    MENDELEY_YIELD_IMPORTANCE_FILENAME,
    MENDELEY_YIELD_RATIO_MODEL_FILENAME,
    YieldRatioModel,
)
from steelselect.schema import Composition, StrengthPrediction


def predict_strength(composition: Composition) -> StrengthPrediction:
    """Return explicitly dummy strength values until a model is available.

    The returned zeroes are placeholders only; they are not predictions for the
    supplied composition.
    """
    # TODO: Replace this placeholder with a validated trained model.
    return {
        "yield_strength_mpa": 0.0,
        "tensile_strength_mpa": 0.0,
        "is_placeholder": True,
    }


def load_mendeley_models(
    models_dir: Path = MENDELEY_MODELS_DIR,
) -> dict[str, Pipeline | YieldRatioModel]:
    """Load the saved tensile model and build the yield model on top of it."""
    tensile_model = joblib.load(models_dir / MENDELEY_TENSILE_MODEL_FILENAME)
    ratio_model = joblib.load(models_dir / MENDELEY_YIELD_RATIO_MODEL_FILENAME)
    return {
        "yield_strength_mpa": YieldRatioModel(ratio_model, tensile_model),
        "tensile_strength_mpa": tensile_model,
    }


def predict_mendeley_strength(
    models: dict[str, Pipeline | YieldRatioModel], composition: Composition, processing_type: str
) -> StrengthPrediction:
    """Predict yield and tensile strength for a composition and processing type.

    Elements the models do not use (including P and S) are ignored.

    These are real model predictions (`is_placeholder=False`), trained on
    handbook-style typical values rather than individual lab measurements;
    callers should present them as such.
    """
    row = {element: composition.get(element, 0.0) for element in MENDELEY_MODEL_ELEMENT_COLUMNS}
    row[PROCESSING_TYPE_COLUMN] = processing_type
    features = pd.DataFrame([row])

    yield_strength = float(models["yield_strength_mpa"].predict(features)[0])
    tensile_strength = float(models["tensile_strength_mpa"].predict(features)[0])

    return {
        "yield_strength_mpa": yield_strength,
        "tensile_strength_mpa": tensile_strength,
        "is_placeholder": False,
    }


def load_permutation_importance(models_dir: Path = MENDELEY_MODELS_DIR) -> dict[str, pd.DataFrame]:
    """Load the saved yield and tensile permutation-importance tables."""
    return {
        "yield_strength_mpa": pd.read_csv(models_dir / MENDELEY_YIELD_IMPORTANCE_FILENAME),
        "tensile_strength_mpa": pd.read_csv(models_dir / MENDELEY_TENSILE_IMPORTANCE_FILENAME),
    }

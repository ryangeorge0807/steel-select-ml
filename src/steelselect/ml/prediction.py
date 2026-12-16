"""Strength prediction interface and development placeholder."""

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

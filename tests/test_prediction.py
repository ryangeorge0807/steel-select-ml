"""Tests for the strength prediction placeholder contract."""

from steelselect.ml.prediction import predict_strength


def test_predict_strength_returns_marked_placeholder_values() -> None:
    """The skeleton prediction must be explicit and independent of a model."""
    prediction = predict_strength({})

    assert prediction == {
        "yield_strength_mpa": 0.0,
        "tensile_strength_mpa": 0.0,
        "is_placeholder": True,
    }

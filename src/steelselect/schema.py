"""Shared input names, units, and generic composition bounds."""

from typing import Mapping, TypedDict

Composition = Mapping[str, float]
CompositionRange = tuple[float, float]

COMPOSITION_INPUT_NAME = "composition"
CARBON_CONTENT_INPUT_NAME = "carbon_content_mass_percent"
TEMPERATURE_INPUT_NAME = "temperature_celsius"

COMPOSITION_UNIT = "mass percent"
TEMPERATURE_UNIT = "degrees Celsius"
STRENGTH_UNIT = "MPa"

VALID_COMPOSITION_MASS_PERCENT_RANGE: CompositionRange = (0.0, 100.0)

YIELD_STRENGTH_OUTPUT_NAME = "yield_strength_mpa"
TENSILE_STRENGTH_OUTPUT_NAME = "tensile_strength_mpa"
PLACEHOLDER_OUTPUT_NAME = "is_placeholder"


class StrengthPrediction(TypedDict):
    """Strength output values and a flag identifying placeholder predictions."""

    yield_strength_mpa: float
    tensile_strength_mpa: float
    is_placeholder: bool

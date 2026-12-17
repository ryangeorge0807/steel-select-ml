"""Request models for the SteelSelect API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from steelselect.ml.data import MENDELEY_MODEL_ELEMENT_COLUMNS, PROCESSING_TYPE_CATEGORIES
from steelselect.phases.lever_rule import MAX_MODEL_CARBON_PERCENT, MAX_MODEL_TEMPERATURE_C

ProcessingType = Literal[tuple(PROCESSING_TYPE_CATEGORIES)]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


# One weight-percent field per model input element; C is required, the rest default to 0.
Composition = create_model(
    "Composition",
    __base__=_Request,
    **{
        element: (float, Field(... if element == "C" else 0.0, ge=0, le=100))
        for element in MENDELEY_MODEL_ELEMENT_COLUMNS
    },
)


class PredictRequest(_Request):
    composition: Composition
    processing_type: ProcessingType


class PhasesRequest(_Request):
    carbon: float = Field(ge=0, le=MAX_MODEL_CARBON_PERCENT)
    temperature_celsius: float = Field(25.0, ge=0, le=MAX_MODEL_TEMPERATURE_C)
    processing_type: ProcessingType | None = None


class RecommendRequest(_Request):
    min_yield_mpa: float = Field(0.0, ge=0)
    min_tensile_mpa: float = Field(0.0, ge=0)
    max_carbon: float | None = Field(None, ge=0)
    max_carbon_equivalent: float | None = Field(None, ge=0)
    allowed_routes: list[ProcessingType] | None = Field(None, min_length=1)
    limit: int = Field(10, ge=1, le=100)

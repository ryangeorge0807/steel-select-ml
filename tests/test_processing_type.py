"""Tests for the keyword-only processing-type parser."""

import pandas as pd
import pytest

from steelselect.ml.data import add_processing_type_column, parse_processing_type


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Annealed 815C (1500F)", "annealed"),
        ("Normalized, 25 mm (1 In.) Round", "normalized"),
        ("Hot Rolled, 19-32 mm (0.75-1.25 In) Round", "hot_rolled"),
        ("Oil Quenched From 830C (1525F), 595C (1100F) Temper", "quenched_and_tempered"),
        ("Mock Carburized, 150C (300F) Temper", "carburized"),
        ("Grade B", "other"),
    ],
)
def test_parse_processing_type_classifies_common_strings(text: str, expected: str) -> None:
    assert parse_processing_type(text) == expected


def test_parse_processing_type_prioritizes_carburized_over_quench_and_temper() -> None:
    text = "Single Quenched And Tempered, Carburized, Oil Quenched, 230C (450F) Temper"

    assert parse_processing_type(text) == "carburized"


def test_add_processing_type_column_does_not_mutate_input() -> None:
    data = pd.DataFrame({"processing_condition": ["Annealed", "Normalized"]})

    result = add_processing_type_column(data)

    assert list(result["processing_type"]) == ["annealed", "normalized"]
    assert "processing_type" not in data.columns

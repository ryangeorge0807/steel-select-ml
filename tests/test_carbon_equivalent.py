"""Tests for the IIW carbon-equivalent calculation."""

import pytest

from steelselect.recommend.carbon_equivalent import calculate_carbon_equivalent


def test_calculate_carbon_equivalent_matches_iiw_formula() -> None:
    composition = {"C": 0.2, "Mn": 1.2, "Cr": 0.3, "Mo": 0.1, "V": 0.05, "Ni": 0.4, "Cu": 0.2}

    ce = calculate_carbon_equivalent(composition)

    assert ce == pytest.approx(0.53)


def test_calculate_carbon_equivalent_treats_missing_elements_as_zero() -> None:
    composition = {"C": 0.2, "Mn": 1.2, "Cr": 0.3}

    ce = calculate_carbon_equivalent(composition)

    assert ce == pytest.approx(0.2 + 1.2 / 6 + 0.3 / 5)

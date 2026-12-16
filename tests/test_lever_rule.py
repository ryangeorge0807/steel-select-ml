"""Tests for the Fe-C lever-rule phase fraction calculation."""

import pytest

from steelselect.phases.lever_rule import calculate_phase_fractions


def test_hypoeutectoid_steel_below_eutectoid_temperature_gives_ferrite_and_cementite() -> None:
    fractions = calculate_phase_fractions(carbon_content_mass_percent=0.4, temperature_celsius=25.0)

    assert fractions["ferrite"] == pytest.approx(0.9432, abs=1e-3)
    assert fractions["cementite"] == pytest.approx(0.0568, abs=1e-3)
    assert fractions["austenite"] == 0.0


def test_eutectoid_composition_matches_textbook_pearlite_cementite_fraction() -> None:
    fractions = calculate_phase_fractions(carbon_content_mass_percent=0.76, temperature_celsius=25.0)

    # Textbook pearlite is ~11% cementite by weight.
    assert fractions["cementite"] == pytest.approx(0.111, abs=1e-2)


def test_hypereutectoid_steel_below_eutectoid_temperature_gives_ferrite_and_cementite() -> None:
    fractions = calculate_phase_fractions(carbon_content_mass_percent=1.1, temperature_celsius=25.0)

    assert fractions["ferrite"] == pytest.approx(0.8379, abs=1e-3)
    assert fractions["cementite"] == pytest.approx(0.1621, abs=1e-3)
    assert fractions["austenite"] == 0.0


def test_pure_iron_above_a3_temperature_is_fully_austenite() -> None:
    fractions = calculate_phase_fractions(carbon_content_mass_percent=0.1, temperature_celsius=950.0)

    assert fractions["austenite"] == pytest.approx(1.0)
    assert fractions["ferrite"] == 0.0
    assert fractions["cementite"] == 0.0


def test_hypereutectoid_steel_above_eutectoid_temperature_gives_austenite_and_cementite() -> None:
    fractions = calculate_phase_fractions(carbon_content_mass_percent=1.0, temperature_celsius=750.0)

    assert fractions["ferrite"] == 0.0
    assert fractions["austenite"] > 0.0
    assert fractions["cementite"] > 0.0
    assert fractions["austenite"] + fractions["cementite"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "carbon,temperature",
    [(0.0, 25.0), (0.4, 25.0), (0.76, 700.0), (1.5, 900.0), (2.0, 1100.0)],
)
def test_phase_fractions_always_sum_to_one(carbon: float, temperature: float) -> None:
    fractions = calculate_phase_fractions(carbon, temperature)

    assert sum(fractions.values()) == pytest.approx(1.0)
    assert all(0.0 <= fraction <= 1.0 for fraction in fractions.values())


def test_carbon_out_of_model_range_raises() -> None:
    with pytest.raises(ValueError):
        calculate_phase_fractions(carbon_content_mass_percent=3.0, temperature_celsius=25.0)


def test_temperature_out_of_model_range_raises() -> None:
    with pytest.raises(ValueError):
        calculate_phase_fractions(carbon_content_mass_percent=0.4, temperature_celsius=-10.0)

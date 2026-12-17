"""Tests for the Fe-C lever-rule phase fraction calculation."""

import pytest

from steelselect.phases.lever_rule import calculate_microconstituent_fractions, calculate_phase_fractions


def test_hypoeutectoid_steel_below_eutectoid_temperature_gives_ferrite_and_cementite() -> None:
    fractions = calculate_phase_fractions(carbon_content_mass_percent=0.4, temperature_celsius=25.0)

    assert fractions["ferrite"] == pytest.approx(0.9432, abs=1e-3)
    assert fractions["cementite"] == pytest.approx(0.0568, abs=1e-3)
    assert fractions["austenite"] == 0.0


def test_eutectoid_composition_matches_textbook_pearlite_cementite_fraction() -> None:
    fractions = calculate_phase_fractions(carbon_content_mass_percent=0.76, temperature_celsius=25.0)

    # Textbook pearlite is ~11% cementite by weight.
    assert fractions["cementite"] == pytest.approx(0.111, abs=1e-2)


@pytest.mark.parametrize("carbon", [0.2, 0.76, 1.0])
def test_lever_rule_matches_hand_calculated_cementite_fraction_below_eutectoid(carbon: float) -> None:
    # Hand calculation: below the eutectoid temperature, every composition is
    # a ferrite (0.022% C) / cementite (6.67% C) mixture, so
    # cementite_fraction = (C - 0.022) / (6.67 - 0.022).
    expected_cementite = (carbon - 0.022) / (6.67 - 0.022)

    fractions = calculate_phase_fractions(carbon_content_mass_percent=carbon, temperature_celsius=25.0)

    assert fractions["cementite"] == pytest.approx(expected_cementite, abs=1e-6)
    assert fractions["ferrite"] == pytest.approx(1.0 - expected_cementite, abs=1e-6)
    assert fractions["austenite"] == 0.0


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


# Hand-worked lever rule just below 727 C:
#   C=0.2:  pro-ferrite = (0.76-0.2)/(0.76-0.022) = 0.56/0.738 = 0.75881
#   C=1.0:  pro-cementite = (1.0-0.76)/(6.67-0.76) = 0.24/5.91 = 0.04061
#   C=2.14: pro-cementite = 1.38/5.91 = 0.23350
@pytest.mark.parametrize(
    "carbon,ferrite,pearlite,cementite",
    [
        (0.0, 1.0, 0.0, 0.0),
        (0.01, 1.0, 0.0, 0.0),
        (0.022, 1.0, 0.0, 0.0),
        (0.2, 0.759, 0.241, 0.0),
        (0.76, 0.0, 1.0, 0.0),
        (1.0, 0.0, 0.9594, 0.0406),
        (2.14, 0.0, 0.7665, 0.2335),
    ],
)
def test_microconstituent_fractions_match_hand_calculation(
    carbon: float, ferrite: float, pearlite: float, cementite: float
) -> None:
    fractions, steps = calculate_microconstituent_fractions(carbon)

    assert fractions["proeutectoid_ferrite"] == pytest.approx(ferrite, abs=5e-4)
    assert fractions["pearlite"] == pytest.approx(pearlite, abs=5e-4)
    assert fractions["proeutectoid_cementite"] == pytest.approx(cementite, abs=5e-4)
    assert sum(fractions.values()) == pytest.approx(1.0)
    assert steps and all(isinstance(step, str) for step in steps)


@pytest.mark.parametrize(
    "carbon,expected_text",
    [
        (0.01, "ferrite solubility"),
        (0.2, "(0.76 - 0.2) / (0.76 - 0.022) = 75.9%"),
        (0.76, "eutectoid"),
        (1.0, "(1 - 0.76) / (6.67 - 0.76) = 4.06%"),
    ],
)
def test_microconstituent_steps_show_the_working(carbon: float, expected_text: str) -> None:
    _, steps = calculate_microconstituent_fractions(carbon)

    assert expected_text in "\n".join(steps)


@pytest.mark.parametrize("carbon", [-0.1, 2.15, 3.0, float("nan")])
def test_microconstituent_carbon_out_of_model_range_raises(carbon: float) -> None:
    with pytest.raises(ValueError):
        calculate_microconstituent_fractions(carbon)

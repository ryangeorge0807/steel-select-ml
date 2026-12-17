"""Lever-rule phase fraction interface.

Boundaries are the standard textbook straight-line approximation of the
Fe-Fe3C equilibrium diagram (eutectoid at 0.76 wt% C / 727 C, A3 from pure
iron at 912 C, Acm up to 2.14 wt% C / 1147 C). This is a slow-cooled
equilibrium model only: it does NOT represent quenched, tempered, or
carburized microstructures (e.g. martensite, bainite, or a carburized
case-to-core carbon gradient), which require a time-temperature
transformation diagram and/or a diffusion model, not a lever-rule
calculation.
"""

from collections.abc import Mapping

EUTECTOID_TEMPERATURE_C = 727.0
EUTECTOID_CARBON_PERCENT = 0.76
CEMENTITE_CARBON_PERCENT = 6.67
ALPHA_FERRITE_CARBON_PERCENT = 0.022
A3_PURE_IRON_TEMPERATURE_C = 912.0
ACM_EUTECTIC_TEMPERATURE_C = 1147.0
ACM_EUTECTIC_CARBON_PERCENT = 2.14

MIN_MODEL_CARBON_PERCENT = 0.0
MAX_MODEL_CARBON_PERCENT = ACM_EUTECTIC_CARBON_PERCENT
MIN_MODEL_TEMPERATURE_C = 0.0
MAX_MODEL_TEMPERATURE_C = ACM_EUTECTIC_TEMPERATURE_C

FERRITE_PHASE_NAME = "ferrite"
AUSTENITE_PHASE_NAME = "austenite"
CEMENTITE_PHASE_NAME = "cementite"


def _carbon_on_a3_line(temperature_celsius: float) -> float:
    """Austenite/ferrite boundary carbon content at a given temperature."""
    span = A3_PURE_IRON_TEMPERATURE_C - EUTECTOID_TEMPERATURE_C
    return (A3_PURE_IRON_TEMPERATURE_C - temperature_celsius) / span * EUTECTOID_CARBON_PERCENT


def _carbon_on_acm_line(temperature_celsius: float) -> float:
    """Austenite/cementite boundary carbon content at a given temperature."""
    span = ACM_EUTECTIC_TEMPERATURE_C - EUTECTOID_TEMPERATURE_C
    carbon_span = ACM_EUTECTIC_CARBON_PERCENT - EUTECTOID_CARBON_PERCENT
    return EUTECTOID_CARBON_PERCENT + (temperature_celsius - EUTECTOID_TEMPERATURE_C) / span * carbon_span


def _lever_rule(composition: float, lower: float, upper: float) -> tuple[float, float]:
    """Return (fraction_lower, fraction_upper) for a composition between two phases."""
    if upper == lower:
        return 1.0, 0.0
    fraction_upper = (composition - lower) / (upper - lower)
    fraction_upper = min(max(fraction_upper, 0.0), 1.0)
    return 1.0 - fraction_upper, fraction_upper


def _check_carbon_range(carbon_content_mass_percent: float) -> None:
    if not (MIN_MODEL_CARBON_PERCENT <= carbon_content_mass_percent <= MAX_MODEL_CARBON_PERCENT):
        raise ValueError(
            f"carbon_content_mass_percent must be between {MIN_MODEL_CARBON_PERCENT} "
            f"and {MAX_MODEL_CARBON_PERCENT}, got {carbon_content_mass_percent}"
        )


def calculate_phase_fractions(
    carbon_content_mass_percent: float, temperature_celsius: float
) -> Mapping[str, float]:
    """Calculate equilibrium ferrite/austenite/cementite fractions.

    Valid for 0-2.14 wt% C and 0-1147 C. Assumes slow cooling to equilibrium
    at the given temperature; it is NOT a model of quenched, tempered, or
    carburized (non-equilibrium) microstructures -- it does not describe the
    actual microstructure of a quenched-and-tempered or carburized steel.
    """
    _check_carbon_range(carbon_content_mass_percent)
    if not (MIN_MODEL_TEMPERATURE_C <= temperature_celsius <= MAX_MODEL_TEMPERATURE_C):
        raise ValueError(
            f"temperature_celsius must be between {MIN_MODEL_TEMPERATURE_C} "
            f"and {MAX_MODEL_TEMPERATURE_C}, got {temperature_celsius}"
        )

    carbon = carbon_content_mass_percent
    fractions = {FERRITE_PHASE_NAME: 0.0, AUSTENITE_PHASE_NAME: 0.0, CEMENTITE_PHASE_NAME: 0.0}

    if temperature_celsius < EUTECTOID_TEMPERATURE_C:
        ferrite, cementite = _lever_rule(carbon, ALPHA_FERRITE_CARBON_PERCENT, CEMENTITE_CARBON_PERCENT)
        fractions[FERRITE_PHASE_NAME] = ferrite
        fractions[CEMENTITE_PHASE_NAME] = cementite
        return fractions

    if carbon <= EUTECTOID_CARBON_PERCENT:
        austenite_boundary = _carbon_on_a3_line(temperature_celsius)
        if carbon >= austenite_boundary:
            fractions[AUSTENITE_PHASE_NAME] = 1.0
        else:
            ferrite, austenite = _lever_rule(carbon, ALPHA_FERRITE_CARBON_PERCENT, austenite_boundary)
            fractions[FERRITE_PHASE_NAME] = ferrite
            fractions[AUSTENITE_PHASE_NAME] = austenite
        return fractions

    austenite_boundary = _carbon_on_acm_line(temperature_celsius)
    if carbon <= austenite_boundary:
        fractions[AUSTENITE_PHASE_NAME] = 1.0
    else:
        austenite, cementite = _lever_rule(carbon, austenite_boundary, CEMENTITE_CARBON_PERCENT)
        fractions[AUSTENITE_PHASE_NAME] = austenite
        fractions[CEMENTITE_PHASE_NAME] = cementite
    return fractions


def calculate_microconstituent_fractions(
    carbon_content_mass_percent: float,
) -> tuple[Mapping[str, float], list[str]]:
    """Calculate slow-cooled mass fractions just below the eutectoid temperature.

    Returns `(fractions, steps)`: `fractions` has the keys
    "proeutectoid_ferrite", "pearlite" and "proeutectoid_cementite" (summing to
    1.0), and `steps` is the lever-rule working as text. Valid for 0-2.14 wt% C.
    At or below the ferrite solubility limit the result is all ferrite; the
    small amount of tertiary cementite is neglected.
    """
    _check_carbon_range(carbon_content_mass_percent)

    carbon = carbon_content_mass_percent
    eutectoid = EUTECTOID_CARBON_PERCENT
    ferrite_limit = ALPHA_FERRITE_CARBON_PERCENT
    cementite_carbon = CEMENTITE_CARBON_PERCENT
    proeutectoid_ferrite = 0.0
    proeutectoid_cementite = 0.0
    steps = [
        f"Lever rule just below {EUTECTOID_TEMPERATURE_C:g} C for {carbon:g} wt% C "
        f"(ferrite {ferrite_limit:g}, eutectoid {eutectoid:g}, cementite {cementite_carbon:g} wt% C)."
    ]

    if carbon <= ferrite_limit:
        proeutectoid_ferrite, pearlite = 1.0, 0.0
        steps.append(
            f"{carbon:g} wt% C is at or below the ferrite solubility limit ({ferrite_limit:g} wt% C): "
            "all ferrite, no pearlite (tertiary cementite neglected)."
        )
    elif carbon < eutectoid:
        proeutectoid_ferrite, pearlite = _lever_rule(carbon, ferrite_limit, eutectoid)
        steps += [
            f"Hypoeutectoid ({carbon:g} < {eutectoid:g}): proeutectoid ferrite forms before pearlite.",
            f"Proeutectoid ferrite = ({eutectoid:g} - {carbon:g}) / ({eutectoid:g} - {ferrite_limit:g}) "
            f"= {proeutectoid_ferrite:.1%}",
            f"Pearlite = ({carbon:g} - {ferrite_limit:g}) / ({eutectoid:g} - {ferrite_limit:g}) "
            f"= {pearlite:.1%}",
        ]
    elif carbon == eutectoid:
        pearlite = 1.0
        steps.append(f"{carbon:g} wt% C is the eutectoid composition: 100% pearlite.")
    else:
        pearlite, proeutectoid_cementite = _lever_rule(carbon, eutectoid, cementite_carbon)
        steps += [
            f"Hypereutectoid ({carbon:g} > {eutectoid:g}): proeutectoid cementite forms before pearlite.",
            f"Proeutectoid cementite = ({carbon:g} - {eutectoid:g}) / ({cementite_carbon:g} - {eutectoid:g}) "
            f"= {proeutectoid_cementite:.2%}",
            f"Pearlite = ({cementite_carbon:g} - {carbon:g}) / ({cementite_carbon:g} - {eutectoid:g}) "
            f"= {pearlite:.2%}",
        ]

    fractions = {
        "proeutectoid_ferrite": proeutectoid_ferrite,
        "pearlite": pearlite,
        "proeutectoid_cementite": proeutectoid_cementite,
    }
    return fractions, steps

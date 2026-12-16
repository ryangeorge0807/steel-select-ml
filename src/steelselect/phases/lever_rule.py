"""Lever-rule phase fraction interface."""

from collections.abc import Mapping


def calculate_phase_fractions(
    carbon_content_mass_percent: float, temperature_celsius: float
) -> Mapping[str, float]:
    """Calculate phase fractions for an Fe-C composition and temperature.

    TODO: Implement after validated diagram boundaries and assumptions are set.
    """
    raise NotImplementedError("TODO: implement the lever rule")

"""Fe-C diagram plotting interface.

Draws the same simplified, straight-line Fe-Fe3C boundaries used by
`steelselect.phases.lever_rule` (0-2.14 wt% C). This is a slow-cooled
equilibrium diagram only, not a predictor of quenched, tempered, or
carburized microstructures.
"""

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from steelselect.phases.lever_rule import (
    ACM_EUTECTIC_CARBON_PERCENT,
    ACM_EUTECTIC_TEMPERATURE_C,
    A3_PURE_IRON_TEMPERATURE_C,
    EUTECTOID_CARBON_PERCENT,
    EUTECTOID_TEMPERATURE_C,
    MAX_MODEL_CARBON_PERCENT,
)

DIAGRAM_TITLE = "Fe-Fe3C phase diagram (simplified) — slow-cooled equilibrium only"


def plot_fe_c_diagram(
    ax: Axes | None = None,
    carbon_content_mass_percent: float | None = None,
    temperature_celsius: float | None = None,
) -> Axes:
    """Plot a simplified Fe-C diagram onto the supplied axes.

    If `carbon_content_mass_percent` is given, mark that composition with a
    vertical dashed line; if `temperature_celsius` is also given, mark the
    exact (carbon, temperature) point. The axes title states the equilibrium,
    slow-cooled-only assumption so this is not mistaken for a prediction of
    non-equilibrium microstructures (martensite, bainite, etc.).
    """
    if ax is None:
        _, ax = plt.subplots()

    ax.plot([0, EUTECTOID_CARBON_PERCENT], [A3_PURE_IRON_TEMPERATURE_C, EUTECTOID_TEMPERATURE_C], "k-")
    ax.plot(
        [EUTECTOID_CARBON_PERCENT, ACM_EUTECTIC_CARBON_PERCENT],
        [EUTECTOID_TEMPERATURE_C, ACM_EUTECTIC_TEMPERATURE_C],
        "k-",
    )
    ax.plot([0, MAX_MODEL_CARBON_PERCENT], [EUTECTOID_TEMPERATURE_C, EUTECTOID_TEMPERATURE_C], "k-")
    ax.plot(EUTECTOID_CARBON_PERCENT, EUTECTOID_TEMPERATURE_C, "ko")
    ax.annotate(
        "Eutectoid",
        xy=(EUTECTOID_CARBON_PERCENT, EUTECTOID_TEMPERATURE_C),
        xytext=(EUTECTOID_CARBON_PERCENT + 0.08, EUTECTOID_TEMPERATURE_C - 40),
    )

    ax.text(1.4, 1000, "Austenite (γ)", ha="center")
    ax.text(0.25, 850, "α + γ", ha="center")
    ax.text(1.8, 900, "γ + Fe3C", ha="center")
    ax.text(0.25, 600, "α + Fe3C (pearlite + ferrite)", ha="center", fontsize=8)

    carbon_axis_limit = MAX_MODEL_CARBON_PERCENT
    if carbon_content_mass_percent is not None and carbon_content_mass_percent > MAX_MODEL_CARBON_PERCENT:
        # Grow the axis rather than silently clipping the marker off-chart.
        carbon_axis_limit = carbon_content_mass_percent * 1.05

    if carbon_content_mass_percent is not None:
        mark_temperature = temperature_celsius if temperature_celsius is not None else 25.0
        label = f"Alloy (C={carbon_content_mass_percent:.2f}%)"
        if carbon_content_mass_percent > MAX_MODEL_CARBON_PERCENT:
            label += " (beyond modeled range)"
        ax.axvline(carbon_content_mass_percent, color="tab:red", linestyle="--", linewidth=1)
        ax.plot(carbon_content_mass_percent, mark_temperature, marker="*", color="tab:red", markersize=14)
        ax.annotate(
            label,
            xy=(carbon_content_mass_percent, mark_temperature),
            xytext=(carbon_content_mass_percent + 0.05, mark_temperature + 60),
            color="tab:red",
        )

    ax.set_xlim(0, carbon_axis_limit)
    ax.set_ylim(0, ACM_EUTECTIC_TEMPERATURE_C + 50)
    ax.set_xlabel("Carbon content (wt% C)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(DIAGRAM_TITLE, fontsize=10)
    return ax

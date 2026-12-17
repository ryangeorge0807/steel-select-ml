"""Tests for the simplified Fe-C diagram plot."""

import matplotlib

matplotlib.use("Agg")

from steelselect.phases.diagram import plot_fe_c_diagram


def test_plot_fe_c_diagram_labels_axes_and_states_equilibrium_only() -> None:
    ax = plot_fe_c_diagram()

    assert "Carbon" in ax.get_xlabel()
    assert "Temperature" in ax.get_ylabel()
    assert "equilibrium" in ax.get_title()
    assert "slow-cooled" in ax.get_title()


def test_plot_fe_c_diagram_marks_the_given_carbon_point() -> None:
    ax = plot_fe_c_diagram(carbon_content_mass_percent=0.4, temperature_celsius=25.0)

    annotations = [text.get_text() for text in ax.texts]
    assert any("Alloy" in text and "0.40" in text for text in annotations)


def test_plot_fe_c_diagram_keeps_an_out_of_range_carbon_point_visible_and_flagged() -> None:
    ax = plot_fe_c_diagram(carbon_content_mass_percent=3.0, temperature_celsius=25.0)

    assert ax.get_xlim()[1] >= 3.0
    annotations = [text.get_text() for text in ax.texts]
    assert any("beyond modeled range" in text for text in annotations)

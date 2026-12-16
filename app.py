"""Streamlit entry point for SteelSelect."""

from pathlib import Path

import pandas as pd
import streamlit as st

from steelselect.ml.data import (
    MENDELEY_COMPOSITION_COLUMNS,
    filter_plain_carbon_or_low_alloy,
    load_mendeley_steel_database,
)
from steelselect.ml.prediction import load_mendeley_models, predict_mendeley_strength
from steelselect.phases.diagram import plot_fe_c_diagram
from steelselect.phases.lever_rule import calculate_phase_fractions
from steelselect.recommend.carbon_equivalent import calculate_carbon_equivalent
from steelselect.recommend.search import search_compositions

RAW_DATA_PATH = Path("data/raw/steel_database_labelled_clusters.xlsx")
PRIMARY_ELEMENTS = ["C", "Mn", "Si", "Cr", "Ni", "Mo"]
TRACE_ELEMENTS = [c for c in MENDELEY_COMPOSITION_COLUMNS if c not in PRIMARY_ELEMENTS]

st.set_page_config(page_title="SteelSelect")
st.title("SteelSelect")
st.caption(
    "Demo scope: plain-carbon and low-alloy steels from the Mendeley "
    "mechanical-properties database (jmwb9ddd43) only."
)
st.warning(
    "Predictions are typical handbook values for a named grade and processing "
    "condition (composition is a per-grade value, not a per-specimen "
    "measurement) — not individual lab measurements, and not a substitute "
    "for a certified material test report."
)


@st.cache_data
def load_training_data() -> pd.DataFrame:
    data = load_mendeley_steel_database(RAW_DATA_PATH)
    return filter_plain_carbon_or_low_alloy(data)


@st.cache_resource
def load_models() -> dict:
    return load_mendeley_models()


try:
    training_data = load_training_data()
    models = load_models()
except FileNotFoundError as exc:
    st.error(
        f"Could not load required files ({exc}). Make sure "
        f"{RAW_DATA_PATH} exists and run "
        "`python scripts/train_mendeley_models.py` to create the models."
    )
    st.stop()

composition_ranges = {
    column: (float(training_data[column].min()), float(training_data[column].max()))
    for column in MENDELEY_COMPOSITION_COLUMNS
}
cluster_options = (
    training_data[["cluster_number", "cluster_label"]]
    .drop_duplicates()
    .sort_values("cluster_number")
)
cluster_label_by_number = dict(
    zip(cluster_options["cluster_number"], cluster_options["cluster_label"])
)

st.header("Composition")
composition: dict[str, float] = {}
primary_columns = st.columns(len(PRIMARY_ELEMENTS))
for widget_column, element in zip(primary_columns, PRIMARY_ELEMENTS):
    default_value = float(training_data[element].median())
    composition[element] = widget_column.number_input(
        f"{element} (wt%)",
        min_value=0.0,
        value=default_value,
        step=0.01,
        format="%.3f",
        key=f"primary_{element}",
    )

with st.expander("Trace elements"):
    trace_columns = st.columns(4)
    for index, element in enumerate(TRACE_ELEMENTS):
        # Default to 0 (not the dataset median) so a composition the user
        # never expands this section for matches exactly what's on screen.
        default_value = 0.0
        composition[element] = trace_columns[index % 4].number_input(
            f"{element} (wt%)",
            min_value=0.0,
            value=default_value,
            step=0.001,
            format="%.4f",
            key=f"trace_{element}",
        )

selected_cluster = st.selectbox(
    "Processing condition",
    options=cluster_options["cluster_number"].tolist(),
    format_func=lambda number: f"{cluster_label_by_number[number]} (cluster {number})",
)

out_of_range_elements = [
    element
    for element in MENDELEY_COMPOSITION_COLUMNS
    if not (composition_ranges[element][0] <= composition[element] <= composition_ranges[element][1])
]
if out_of_range_elements:
    ranges_text = ", ".join(
        f"{element} (trained on {composition_ranges[element][0]:.3f}-{composition_ranges[element][1]:.3f})"
        for element in out_of_range_elements
    )
    st.warning(
        "Input outside the training data range for: "
        f"{ranges_text}. Treat this prediction as an extrapolation."
    )

st.header("Predicted strength")
prediction = predict_mendeley_strength(models, composition, cluster_number=int(selected_cluster))
prediction_columns = st.columns(2)
prediction_columns[0].metric("Yield strength", f"{prediction['yield_strength_mpa']:.0f} MPa")
prediction_columns[1].metric("Tensile strength", f"{prediction['tensile_strength_mpa']:.0f} MPa")

st.header("Carbon equivalent (IIW)")
carbon_equivalent = calculate_carbon_equivalent(composition)
st.metric("CE", f"{carbon_equivalent:.3f}")

st.header("Phase fractions")
st.caption("Slow-cooled equilibrium only — not a model of quenched/tempered microstructures.")
temperature_celsius = st.slider("Temperature (°C)", min_value=0, max_value=1100, value=25, step=5)
try:
    phase_fractions = calculate_phase_fractions(composition["C"], float(temperature_celsius))
    phase_columns = st.columns(3)
    phase_columns[0].metric("Ferrite", f"{phase_fractions['ferrite'] * 100:.1f}%")
    phase_columns[1].metric("Austenite", f"{phase_fractions['austenite'] * 100:.1f}%")
    phase_columns[2].metric("Cementite", f"{phase_fractions['cementite'] * 100:.1f}%")
except ValueError as exc:
    phase_fractions = None
    st.warning(str(exc))

st.header("Fe-C diagram")
diagram_axes = plot_fe_c_diagram(
    carbon_content_mass_percent=composition["C"], temperature_celsius=float(temperature_celsius)
)
st.pyplot(diagram_axes.figure)

st.header("Recommend a grade")
st.caption(
    "Searches the historical plain-carbon/low-alloy rows for the lowest-carbon "
    "grade meeting your strength targets."
)
recommend_columns = st.columns(3)
minimum_yield = recommend_columns[0].number_input(
    "Minimum yield strength (MPa)", min_value=0.0, value=500.0, step=10.0
)
minimum_tensile = recommend_columns[1].number_input(
    "Minimum tensile strength (MPa)", min_value=0.0, value=700.0, step=10.0
)
maximum_carbon = recommend_columns[2].number_input(
    "Maximum carbon (wt%)", min_value=0.0, value=0.5, step=0.01
)

if st.button("Search historical grades"):
    recommendations = search_compositions(
        training_data,
        target_strengths_mpa={
            "yield_strength_mpa": minimum_yield,
            "tensile_strength_mpa": minimum_tensile,
        },
        composition_ranges={"C": (0.0, maximum_carbon)},
    )
    if len(recommendations) == 0:
        st.info("No historical grade in this dataset meets these targets.")
    else:
        st.dataframe(recommendations)

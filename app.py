"""Streamlit entry point for SteelSelect."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from steelselect.ml.coverage import silicon_coverage_warning
from steelselect.ml.data import (
    MENDELEY_MODEL_ELEMENT_COLUMNS,
    PROCESSING_TYPE_CATEGORIES,
    PROCESSING_TYPE_DISPLAY_NAMES,
    add_processing_type_column,
    filter_plain_carbon_or_low_alloy,
    load_mendeley_steel_database,
)
from steelselect.ml.prediction import (
    load_mendeley_models,
    load_permutation_importance,
    predict_mendeley_strength,
)
from steelselect.phases.diagram import plot_fe_c_diagram
from steelselect.phases.lever_rule import calculate_microconstituent_fractions, calculate_phase_fractions
from steelselect.recommend.carbon_equivalent import calculate_carbon_equivalent
from steelselect.recommend.search import search_compositions

RAW_DATA_PATH = Path("data/raw/steel_database_labelled_clusters.xlsx")
PRIMARY_ELEMENTS = ["C", "Mn", "Si", "Cr", "Ni", "Mo"]
TRACE_ELEMENTS = [c for c in MENDELEY_MODEL_ELEMENT_COLUMNS if c not in PRIMARY_ELEMENTS]

# Processing routes whose actual microstructure the slow-cooled-equilibrium
# lever rule does not describe (quenched/tempered martensite or bainite,
# or a carburized case-to-core carbon gradient).
NON_EQUILIBRIUM_PROCESSING_TYPES = {"quenched_and_tempered", "carburized"}

TOP_N_IMPORTANCE_FEATURES = 10


def _plot_feature_importance(ax: plt.Axes, importance: pd.DataFrame, title: str) -> None:
    plot_data = importance.sort_values("importance_mean").tail(TOP_N_IMPORTANCE_FEATURES)
    ax.barh(
        plot_data["feature"],
        plot_data["importance_mean"],
        xerr=plot_data["importance_std"],
        color="tab:blue",
    )
    ax.set_xlabel("Permutation importance (held-out R2 drop)")
    ax.set_title(title, fontsize=10)


st.set_page_config(page_title="SteelSelect", layout="wide")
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
    data = filter_plain_carbon_or_low_alloy(data)
    return add_processing_type_column(data)


@st.cache_resource
def load_models() -> dict:
    return load_mendeley_models()


@st.cache_data
def load_importance() -> dict:
    return load_permutation_importance()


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

try:
    feature_importance = load_importance()
except FileNotFoundError:
    feature_importance = None

composition_ranges = {
    column: (float(training_data[column].min()), float(training_data[column].max()))
    for column in MENDELEY_MODEL_ELEMENT_COLUMNS
}
available_processing_types = [
    processing_type
    for processing_type in PROCESSING_TYPE_CATEGORIES
    if processing_type in set(training_data["processing_type"])
]

predict_tab, phase_tab, recommend_tab = st.tabs(["Predict", "Phase Analysis", "Recommend"])

with predict_tab:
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
        st.caption("P and S are not inputs: the strength models do not use them.")
        trace_columns = st.columns(4)
        for index, element in enumerate(TRACE_ELEMENTS):
            # Default to 0 (not the dataset median) so a composition the
            # user never expands this section for matches what's on screen.
            default_value = 0.0
            composition[element] = trace_columns[index % 4].number_input(
                f"{element} (wt%)",
                min_value=0.0,
                value=default_value,
                step=0.001,
                format="%.4f",
                key=f"trace_{element}",
            )

    selected_processing_type = st.selectbox(
        "Processing type",
        options=available_processing_types,
        format_func=lambda value: PROCESSING_TYPE_DISPLAY_NAMES[value],
    )

    out_of_range_elements = [
        element
        for element in MENDELEY_MODEL_ELEMENT_COLUMNS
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

    silicon_warning = silicon_coverage_warning(
        training_data, composition["Si"], selected_processing_type
    )
    if silicon_warning:
        st.warning(silicon_warning)

    st.header("Predicted strength")
    prediction = predict_mendeley_strength(models, composition, processing_type=selected_processing_type)
    prediction_columns = st.columns(2)
    with prediction_columns[0].container(border=True):
        st.metric("Yield strength", f"{prediction['yield_strength_mpa']:.0f} MPa")
    with prediction_columns[1].container(border=True):
        st.metric("Tensile strength", f"{prediction['tensile_strength_mpa']:.0f} MPa")

    st.header("Carbon equivalent (IIW)")
    carbon_equivalent = calculate_carbon_equivalent(composition)
    with st.container(border=True):
        st.metric("Carbon equivalent (CE)", f"{carbon_equivalent:.3f}")

    if feature_importance is not None:
        with st.expander("Feature importance (permutation, held-out folds)"):
            st.caption(
                "Each bar is the average drop in held-out R2 when that "
                "feature's values are shuffled, averaged across the 5 "
                "GroupKFold test folds — measured on data the model did not "
                "train on, not an in-sample fit score."
            )
            importance_columns = st.columns(2)
            with importance_columns[0]:
                fig, ax = plt.subplots()
                _plot_feature_importance(ax, feature_importance["yield_strength_mpa"], "Yield strength")
                st.pyplot(fig)
            with importance_columns[1]:
                fig, ax = plt.subplots()
                _plot_feature_importance(ax, feature_importance["tensile_strength_mpa"], "Tensile strength")
                st.pyplot(fig)
    else:
        st.info(
            "Feature importance not available — run "
            "`python scripts/train_mendeley_models.py` to generate it."
        )

with phase_tab:
    st.header("Phase fractions")
    st.caption(
        "Slow-cooled equilibrium only — does not describe quenched, "
        "tempered, or carburized microstructures (martensite, bainite, or a "
        "carburized case-to-core carbon gradient)."
    )
    if selected_processing_type in NON_EQUILIBRIUM_PROCESSING_TYPES:
        st.warning(
            f"Selected processing type is "
            f"'{PROCESSING_TYPE_DISPLAY_NAMES[selected_processing_type]}'. The "
            "ferrite/austenite/cementite fractions below are an equilibrium, "
            "slow-cooled calculation — they do NOT describe the actual "
            "microstructure this processing route produces."
        )

    temperature_celsius = st.slider("Temperature (°C)", min_value=0, max_value=1100, value=25, step=5)
    try:
        phase_fractions = calculate_phase_fractions(composition["C"], float(temperature_celsius))
        phase_columns = st.columns(3)
        for phase_column, phase_name in zip(phase_columns, ["ferrite", "austenite", "cementite"]):
            with phase_column.container(border=True):
                st.metric(phase_name.capitalize(), f"{phase_fractions[phase_name] * 100:.1f}%")
    except ValueError as exc:
        st.warning(str(exc))

    st.header("Microconstituents just below 727 °C")
    st.caption("Slow-cooled equilibrium only; independent of the temperature slider.")
    try:
        microconstituents, working_steps = calculate_microconstituent_fractions(composition["C"])
        microconstituent_columns = st.columns(3)
        for column, (name, fraction) in zip(microconstituent_columns, microconstituents.items()):
            with column.container(border=True):
                st.metric(name.replace("_", " ").capitalize(), f"{fraction * 100:.2f}%")
        st.markdown("\n".join(f"{number}. {step}" for number, step in enumerate(working_steps, 1)))
    except ValueError as exc:
        st.warning(str(exc))

    st.header("Fe-C diagram")
    diagram_axes = plot_fe_c_diagram(
        carbon_content_mass_percent=composition["C"], temperature_celsius=float(temperature_celsius)
    )
    st.pyplot(diagram_axes.figure)

with recommend_tab:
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

"""Streamlit entry point for SteelSelect."""

import streamlit as st

st.set_page_config(page_title="SteelSelect")
st.title("SteelSelect")
st.info(
    "This project skeleton is ready for composition inputs, strength "
    "predictions, phase analysis, and recommendations."
)
st.warning(
    "Strength predictions are placeholders only; a trained model is not "
    "available yet."
)

# TODO: Add the composition input form and connect the analysis modules.

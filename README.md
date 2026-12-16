# SteelSelect

SteelSelect is a Python web tool skeleton for predicting steel yield and
tensile strength from alloy composition, exploring phase fractions in the
iron-carbon (Fe-C) system, and recommending compositions.

The project is intentionally a skeleton. It contains no alloy dataset, trained
model, phase-boundary data, or implemented recommendation logic. Strength
predictions currently return clearly marked dummy values.

## Setup

Use Python 3.10 or later. From the repository root, create and activate a
virtual environment:

```shell
python -m venv .venv
```

On Windows, activate it with:

```shell
.venv\Scripts\activate
```

On macOS or Linux, activate it with:

```shell
source .venv/bin/activate
```

Install the project dependencies:

```shell
python -m pip install -r requirements.txt
```

## Run the application

Start the Streamlit app from the repository root:

```shell
streamlit run app.py
```

The entry point currently displays the project status. The composition form
and model-backed outputs are TODOs.

Run the focused tests with:

```shell
python -m pytest
```

## Module ownership

- **ML developer:** `src/steelselect/ml/` for data loading, preprocessing,
  training, and prediction.
- **Phase analysis and UI developer:** `src/steelselect/phases/`,
  `src/steelselect/recommend/`, and `app.py`.
- **Shared:** `src/steelselect/schema.py` defines input names, units, and
  generic composition bounds. Coordinate changes to this module across both
  owners.

Developer names are intentionally not assigned in this skeleton.

## Project layout

- `data/raw/` and `data/processed/` are reserved for datasets; no data is
  included.
- `models/` is reserved for saved model files; no model is included.
- `notebooks/` is reserved for exploration.
- `tests/` contains automated tests.

## Placeholder behavior

`steelselect.ml.prediction.predict_strength(composition)` returns zero-valued
yield and tensile strength fields with `is_placeholder` set to `True`. These
values are not predictions for the supplied composition and must not be used
for engineering decisions.

The phase, plotting, data, preprocessing, training, and recommendation
functions are typed interfaces with TODOs and raise `NotImplementedError`
until implemented.

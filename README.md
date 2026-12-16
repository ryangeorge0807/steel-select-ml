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

- `data/raw/` contains `steelbench_core_open.csv` (SteelBench, CC BY 4.0; see
  `data/raw/LICENSE` and `data/raw/DATASET_CARD.md`) and `data/processed/` is
  reserved for derived datasets; none is included yet.
- `models/` is reserved for saved model files; no trained model is included.
- `notebooks/` is reserved for exploration.
- `tests/` contains automated tests.

## Placeholder behavior

`steelselect.ml.prediction.predict_strength(composition)` returns zero-valued
yield and tensile strength fields with `is_placeholder` set to `True`. These
values are not predictions for the supplied composition and must not be used
for engineering decisions.

The phase, plotting, preprocessing, and recommendation functions are typed
interfaces with TODOs and raise `NotImplementedError` until implemented.
`steelselect.ml.data.filter_nims_source` and the model comparison in
`steelselect.ml.training` are implemented and tested (see below); no model
from that comparison is wired into `predict_strength` yet.

## NIMS tensile-strength model comparison

`steelselect.ml.training.evaluate_nims_tensile_models` compares a mean-only
dummy, ridge regression, and a random forest (library defaults, no tuning) at
predicting `tensile_strength` from composition (`C, Mn, Si, Cr, Ni, Mo, Cu`)
for the NIMS rows of `steelbench_core_open.csv`. Evaluation uses 5-fold
`GroupKFold`, grouping rows by identical composition so that rows sharing a
composition never split across train and test. Run it with:

```shell
python -m pytest tests/test_training.py
```

or reproduce the metrics directly:

```python
import pandas as pd
from steelselect.ml.training import evaluate_nims_tensile_models, summarize_fold_metrics

df = pd.read_csv("data/raw/steelbench_core_open.csv")
summary = summarize_fold_metrics(evaluate_nims_tensile_models(df))
```

Averaged across the 5 folds:

| Model | MAE (MPa) | RMSE (MPa) | R2 |
| --- | --- | --- | --- |
| dummy_mean | 111.7 | 136.5 | -0.04 |
| ridge | 73.3 | 86.1 | 0.58 |
| random_forest | 70.0 | 83.5 | 0.60 |

### Dataset limitations

- **NIMS only.** These numbers describe only the 360 NIMS rows of the 1,360
  in the raw file. The EMK and Kaggle sources were excluded and are not
  covered by this comparison.
- **Tensile strength only, not yield strength.** NIMS rows have no
  `yield_strength` values at all (100% missing), so only `tensile_strength`
  was modeled.
- **No heat treatment recorded.** `austenitize_T`, `temper_T`, and
  `quench_medium` are 100% missing for NIMS. The 360 rows reduce to 120
  unique compositions with exactly 3 rows each, and every one of those 120
  compositions shows a nonzero spread in `tensile_strength` across its 3
  rows (median spread ~190 MPa, max 278 MPa) — almost certainly different
  unrecorded heat-treatment states of the same alloy. This caps achievable
  R2 from composition alone and should not be mistaken for label noise.

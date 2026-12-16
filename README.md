# SteelSelect

SteelSelect is a Python web tool skeleton for predicting steel yield and
tensile strength from alloy composition, exploring phase fractions in the
iron-carbon (Fe-C) system, and recommending compositions.

The project started as a skeleton; it now has a working demo (see
"SteelSelect demo" below) scoped to plain-carbon/low-alloy steels from one
dataset. The original generic `predict_strength` interface is still an
unimplemented placeholder — see "Placeholder behavior" below for exactly
what is and isn't real.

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

The app needs the trained Mendeley models on disk first (they are gitignored
under `models/`, so run this once per clone/checkout):

```shell
python scripts/train_mendeley_models.py
```

Then start the Streamlit app from the repository root:

```shell
streamlit run app.py
```

The app covers composition + processing inputs, predicted yield/tensile
strength, phase fractions, an Fe-C diagram, carbon equivalent, and a
minimum-strength/maximum-carbon grade recommender — see "SteelSelect demo"
below for scope and limitations.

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
  `data/raw/LICENSE` and `data/raw/DATASET_CARD.md`) and
  `steel_database_labelled_clusters.xlsx` (Mendeley jmwb9ddd43, CC BY 4.0).
  `data/processed/` is reserved for derived datasets; none is included yet.
- `models/` holds the saved Mendeley joblib pipelines produced by
  `scripts/train_mendeley_models.py`; it's gitignored, so run that script
  after cloning.
- `scripts/` holds standalone, re-runnable entry points (currently just the
  Mendeley training script).
- `notebooks/` is reserved for exploration.
- `tests/` contains automated tests.

## Placeholder behavior

`steelselect.ml.prediction.predict_strength(composition)` is the original,
still-unimplemented generic interface: it returns zero-valued yield and
tensile strength fields with `is_placeholder` set to `True` and must not be
used for engineering decisions. The Mendeley-backed path
(`predict_mendeley_strength`, used by `app.py`) returns real model
predictions (`is_placeholder=False`) — see "SteelSelect demo" below for what
those predictions actually represent.

`steelselect.ml.preprocessing` is still an unimplemented TODO interface.
`steelselect.ml.data.filter_nims_source`, the NIMS model comparison in
`steelselect.ml.training`, the Mendeley loading/filtering/training/prediction
path, the lever rule, the Fe-C diagram, the carbon-equivalent calculation,
and the composition recommender are implemented and tested.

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

## SteelSelect demo (Mendeley plain-carbon/low-alloy)

`app.py` is a working demo built on the Mendeley "A database of mechanical
properties of steels" dataset (jmwb9ddd43, CC BY 4.0), filtered to
plain-carbon and low-alloy rows only (3,125 of 3,234 rows; see
`steelselect.ml.data.filter_plain_carbon_or_low_alloy` for the exact
AISI/SAE-style rule). It covers:

- Composition + processing-cluster inputs, with a warning when an input is
  outside the training data's range for that element.
- Predicted yield and tensile strength from two random forests (inputs: all
  reported composition elements except Fe, plus `cluster_number` as a
  one-hot categorical; no hyperparameter tuning).
- Phase fractions from the lever rule and a simplified Fe-C diagram with the
  alloy's carbon content marked — both explicitly labelled "slow-cooled
  equilibrium only": they do not model quenched/tempered microstructures.
- IIW carbon equivalent.
- A recommender that searches the historical rows for the lowest-carbon
  grade meeting a minimum yield/tensile strength target.

### Model evaluation

`scripts/train_mendeley_models.py` evaluates a mean-per-cluster baseline
against the random forest with 5-fold `GroupKFold` (grouped by identical
composition, so rows sharing a composition never split across train and
test), then fits final models on all the data and saves them to `models/`.

| Target | Model | MAE (MPa) | RMSE (MPa) | R2 |
| --- | --- | --- | --- | --- |
| yield_strength_mpa | mean_per_cluster | 166.2 | 218.2 | 0.35 |
| yield_strength_mpa | random_forest | 122.9 | 184.5 | 0.52 |
| tensile_strength_mpa | mean_per_cluster | 169.3 | 226.8 | 0.35 |
| tensile_strength_mpa | random_forest | 124.1 | 187.4 | 0.53 |

### Demo limitations

- **Handbook/nominal values, not lab measurements.** Composition is a
  per-named-grade value (3,125 rows collapse to a few hundred unique
  compositions) and `Fe` is an exact computed balance, not an independent
  measurement. The app states this directly; treat predictions as typical
  values for a grade and processing condition, not a certified test report.
- **Phase fractions and the Fe-C diagram assume slow-cooled equilibrium**
  and do not represent martensite, bainite, or other quench/temper
  microstructures — that needs a CCT/TTT diagram, which this project does
  not implement.
- **The recommender only returns grades already in the historical data**; it
  does not synthesize new compositions.

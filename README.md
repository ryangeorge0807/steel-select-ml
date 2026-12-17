# SteelSelect

SteelSelect estimates the yield and tensile strength of plain-carbon and
low-alloy steels from their composition and processing route. It is a
screening tool for early material selection, not a replacement for lab
testing.

![SteelSelect landing page](assets/landing.jpg)

## What it does

- **Predict strength.** Set the content of 15 alloying elements with sliders
  and choose a processing route (annealed, normalized, hot rolled, quenched and
  tempered, carburized or other). Random-forest models trained on 3125 handbook
  records (308 compositions) return yield and tensile strength with their
  typical error, plus the IIW carbon equivalent and a weldability note.
  Results update as the sliders move.
- **Flag unreliable inputs.** Warnings appear when a value is outside the
  training range, or when a route has almost no silicon data.
- **Phase analysis.** A simplified Fe-C diagram shows equilibrium phase
  fractions and microconstituents for a chosen carbon content and
  temperature, with the lever-rule working written out.
- **Recommend a grade.** Search the dataset for existing grades that meet a
  minimum yield and tensile strength, with optional limits on carbon and
  carbon equivalent.
- **Method and limitations.** Dataset credit, cross-validated model metrics
  and feature importance.

![Predict tab with composition sliders and predicted strengths](assets/predict.jpg)

The web page is served by a FastAPI backend and works offline. A Streamlit
version (`app.py`) offers prediction, phase analysis and grade search. The
original generic `predict_strength` interface from the project skeleton is
still a placeholder; see "Placeholder behavior" below.

## Setup

Use Python 3.10 or later. Run every command from the repository root.
The `pip install -e .` step installs the `steelselect` package from `src/`;
without it the training script and the app fail with
`No module named steelselect`.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
```

In Command Prompt, activate with `.venv\Scripts\activate.bat` instead.

Linux or macOS:

```shell
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run the application

The app needs the trained Mendeley models on disk first (they are gitignored
under `models/`, so run this once per clone/checkout). With the virtual
environment active, the commands are the same on Windows and Linux:

```shell
python scripts/train_mendeley_models.py
streamlit run app.py
```

The HTTP API (`/api/meta`, `/api/predict`, `/api/phases`, `/api/recommend`,
`/api/importance`; interactive docs at `/docs`) uses the same trained models.
It also serves `src/steelselect/web/` at `/` if that directory exists:

```shell
python -m uvicorn steelselect.api.main:app --port 8000
```

The web page (`index.html`, `app.js`, `layout.css`, `theme.css`) is plain
HTML, CSS and JavaScript with no build step or CDN, so it works offline. Two
open-licence fonts are bundled in `web/fonts/` (SIL OFL, licence files
alongside): Big Shoulders for headings and Archivo for text and numbers. It opens on a full-screen landing section: the name, a one-line
summary, a bar of steel that heats from grey to orange as the carbon slider
rises (with a carbon scale under it), a "Start predicting" button, and dataset figures read from `/api/meta`.
Below it are four tabs (Predict, Phase analysis, Recommend, Method and
limitations).

Every composition input (C, Mn, Si, Cr, Ni, Mo and the trace elements V, Cu,
Al, N, Ti, Zr, Nb, B, Co) is a slider with a linked number box. The lighter part
of each track is the training range from the metadata; the number box accepts
values beyond the slider, and those still raise the out-of-range warning.
Predictions update about 250 ms after a slider stops, and a newer request
cancels an older one. Each slider is a real `<input type="range">`: arrow keys
step, Shift+arrow steps ten times, and screen readers get the value through
`aria-valuetext`. The processing route is a segmented button group. On the
Phase analysis tab, carbon and temperature sliders move the Fe-C marker and the
phase bars live.

The palette is graphite with one ember-orange accent and steel blue-grey for
labels. Inputs and route buttons sit in recessed slots, and the selected route
is a raised steel button. The lab-testing notice and all warnings are dark cards with an amber
edge. The thumb glow, easing, count-up and tile tilt are turned off when the
system asks for reduced motion.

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
- `scripts/` holds standalone, re-runnable entry points: the Mendeley
  training script and `compare_feature_sets.py` (see "Feature-set
  comparison" below).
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
AISI/SAE-style rule). The app has three tabs:

- **Predict** — composition inputs (primary elements, plus trace elements other than P
  and S in an expander defaulting to 0) and a processing-type dropdown with readable
  labels ("Quenched & tempered", not `quenched_and_tempered`); a warning
  when an input is outside the training data's range for that element;
  predicted yield and tensile strength as large metric cards from two
  random forests (tensile strength, and the yield/tensile ratio — see "Yield
  as ratio x tensile"; inputs: all reported composition elements except Fe, P and S (see "Model
  without P and S"), plus
  `processing_type` as a one-hot categorical — see "Feature-set comparison"
  for why `processing_type` replaced `cluster_number`; no hyperparameter
  tuning); IIW carbon equivalent; and a permutation-feature-importance
  chart (see "Feature importance" below).
- **Phase Analysis** — phase fractions from the lever rule and a simplified
  Fe-C diagram with the alloy's carbon content marked, both explicitly
  labelled "slow-cooled equilibrium only"; if the selected processing type
  is `quenched_and_tempered` or `carburized`, an explicit warning that these
  equilibrium fractions do not describe that route's actual microstructure
  (see "Demo limitations").
- **Recommend** — searches the historical rows for the lowest-carbon grade
  meeting a minimum yield/tensile strength target.

### Model evaluation

`scripts/train_mendeley_models.py` evaluates a mean-per-processing-type
baseline against the random forest with 5-fold `GroupKFold` (grouped by
identical composition, so rows sharing a composition never split across
train and test), then fits final models on all the data and saves them to
`models/`.

| Target | Model | MAE (MPa) | RMSE (MPa) | R2 |
| --- | --- | --- | --- | --- |
| yield_strength_mpa | mean_per_processing_type | 175.7 ± 10.6 | 227.1 ± 23.5 | 0.30 ± 0.06 |
| yield_strength_mpa | random_forest (ratio x tensile) | 123.6 ± 12.2 | 178.0 ± 19.5 | 0.56 ± 0.11 |
| tensile_strength_mpa | mean_per_processing_type | 182.0 ± 17.7 | 238.0 ± 26.3 | 0.29 ± 0.12 |
| tensile_strength_mpa | random_forest | 121.5 ± 22.1 | 180.2 ± 20.1 | 0.57 ± 0.19 |

Values are mean ± standard deviation across the 5 folds. The spread is wide
relative to the mean (R2 std is roughly a fifth to a third of the mean R2
for the random forest), so treat the point estimates above as indicative,
not precise.

### Model without P and S

With P and S as inputs, phosphorus ranked third in tensile permutation
importance and raising P from 0.02 to 0.04 % lowered predicted tensile
strength (by about 110 MPa in the case first reported; 41 to 349 MPa across
processing types with Mn, Si, Cr, Ni, Mo at their medians and other elements
0). That is opposite to real metallurgy, where P is a solid-solution
strengthener. Both variants below use the same GroupKFold folds, grouped by
the full composition including P and S. Yield uses ratio x tensile.

| Target | Variant | MAE (MPa) | RMSE (MPa) | R2 |
| --- | --- | --- | --- | --- |
| tensile_strength_mpa | with P, S | 123.6 ± 15.1 | 180.9 ± 12.6 | 0.573 ± 0.147 |
| tensile_strength_mpa | without P, S (used) | 121.5 ± 22.1 | 180.2 ± 20.1 | 0.570 ± 0.190 |
| yield_strength_mpa | with P, S | 123.7 ± 8.8 | 178.2 ± 15.2 | 0.561 ± 0.096 |
| yield_strength_mpa | without P, S (used) | 123.6 ± 12.2 | 178.0 ± 19.5 | 0.561 ± 0.106 |

Mean R2 changes by 0.003 or less, under the 0.03 limit we set, so P and S
were removed from the production models and the app's inputs. The fold-to-fold
spread did grow: the worst tensile fold fell from R2 0.33 to 0.24.
Removing the inputs means the models say nothing about P or S; it does not
make them model their real effects. Re-run
`python scripts/train_mendeley_models.py` if you have models saved before
this change. `scripts/compare_feature_sets.py` prints this table.

### Yield as ratio x tensile

Two independent forests can predict a yield strength above the tensile
strength, which is physically inconsistent. Both options below were compared
with the same GroupKFold folds (grouped by composition); they share the same
tensile model.

| Yield approach | Yield MAE (MPa) | Yield R2 | Held-out yield > tensile | Grid yield > tensile |
| --- | --- | --- | --- | --- |
| separate models (previous) | 118.9 ± 13.2 | 0.58 ± 0.13 | 1.3 ± 1.8 % | 0 % |
| ratio x tensile (used) | 123.6 ± 12.2 | 0.56 ± 0.11 | 0 % | 0 % |

The model now predicts `yield = min(ratio, 1) x tensile`. It costs about
0.02 in yield R2 and 5 MPa in MAE (within the fold-to-fold spread, and under
the 0.05 R2 drop we set as the limit) and guarantees yield <= tensile.

The grid is C 0.10-1.00 % in 0.05 steps for all six processing types (114
points), with Mn, Si, Cr, Ni and Mo at their training medians and all other
elements 0 (the app's input defaults). Grid predictions come from models
fitted on all rows. Both approaches here exclude P and S. (With P and S, the
separate models had yield > tensile on 14.0 % of the grid.)

Data oddity: two rows (entries 1357 and 2664, ASTM A611 Grade D) list yield
360 MPa above tensile 275 MPa, possibly swapped in the source. They are used
unchanged; only the predicted ratio is clipped.

`scripts/train_mendeley_models.py` prints this comparison.

### Feature importance

`compute_permutation_importance` (in `steelselect.ml.training`) measures
each feature's contribution by shuffling it on the held-out test rows of
each GroupKFold fold — never on training rows — and recording the drop in
R2, then averaging across folds. `scripts/train_mendeley_models.py` saves
the result to `models/mendeley_{target}_permutation_importance.csv`, and the
app's Predict tab renders it as a bar chart (with error bars across folds)
for yield and tensile. `processing_type` is consistently the single most
important feature for both targets, ahead of every individual composition
element.

### Feature-set comparison (composition alone vs. +cluster vs. +processing type)

`cluster_number` is a label the Mendeley dataset's own authors assigned by
an undocumented method, before any train/test split existed, and its
per-cluster mean strength varies widely (yield means from ~366 to ~837 MPa
across the 12 clusters). That raised a question in review: is the random
forest's gain over the baseline partly a circularity artifact of that label,
rather than a reproducible processing signal a new composition could really
be assigned?

`scripts/compare_feature_sets.py` checks this by evaluating three feature
sets with the *same* GroupKFold fold assignment (so any difference is the
feature set, not which rows landed in which fold): composition alone,
composition + `cluster_number`, and composition + a `processing_type`
parsed from the free-text `processing_condition` column using simple
keyword rules only (`annealed`, `normalized`, `hot_rolled`,
`quenched_and_tempered`, `carburized`, `other` — never property values, so
the category is derivable for a brand-new, unmeasured composition).

The yield rows in this table use a forest that predicts yield directly, not
the ratio x tensile model now in production. All feature sets in this table
also include P and S, which the production models no longer use.

| Target | Feature set | MAE (MPa) | R2 |
| --- | --- | --- | --- |
| yield_strength_mpa | composition only | 157.8 ± 18.3 | 0.40 ± 0.11 |
| yield_strength_mpa | + cluster_number | 122.9 ± 18.2 | 0.52 ± 0.19 |
| yield_strength_mpa | + processing_type | 119.4 ± 8.5 | 0.59 ± 0.09 |
| tensile_strength_mpa | composition only | 150.9 ± 18.2 | 0.45 ± 0.18 |
| tensile_strength_mpa | + cluster_number | 124.1 ± 27.4 | 0.53 ± 0.27 |
| tensile_strength_mpa | + processing_type | 123.6 ± 15.1 | 0.57 ± 0.15 |

Conclusions:

- Composition alone already carries real signal (R2 0.40/0.45), so the
  models are not solely relying on cluster or processing metadata.
- A simple, property-blind, keyword-derived `processing_type` matches or
  beats `cluster_number` on every metric, with a noticeably *lower*
  fold-to-fold standard deviation. That is evidence against the circularity
  concern: if `cluster_number`'s apparent predictive power were mostly a
  leakage artifact of the dataset's own clustering, a crude text rule
  derived from the same free-text field would not be expected to do as
  well or better.
- The six `processing_type` buckets are not a clean refinement of the 12
  clusters: the script's cluster_label-vs-processing_type cross-check flags
  7 of 24 observed (cluster_label, processing_type) pairs as mismatches.
  For example, the cluster labelled "Normalized — easy-to-machine stock
  (cold drawn)" contains 66 rows the text rule classifies as `annealed` and
  48 as `hot_rolled`; the cluster labelled "Quenched (oil) — general-purpose
  steel (tested)" contains rows classified `annealed`, `carburized`,
  `hot_rolled`, and `normalized`. Several of the 12 clusters are thematically
  mixed rather than one-processing-type buckets, so `cluster_label` text
  should not be read as a literal description of every row in it.
- Following this comparison, the app and saved models switched from
  composition + `cluster_number` to composition + `processing_type` (see
  "Model evaluation" above for the updated numbers). `cluster_number` and
  `cluster_label` are kept in the loaded data and in
  `MENDELEY_FEATURE_SET_CONFIGS` only so `scripts/compare_feature_sets.py`
  can still be re-run for this comparison; they are no longer part of the
  production model or the UI.

### Model metadata

`scripts/train_mendeley_models.py` also writes `models/metadata.json`,
read with `steelselect.ml.metadata.load_model_metadata()`. It holds
`data_source`, `n_rows`, `n_unique_compositions` (over all reported
elements, including P and S), `training_ranges` (min/max per model input
element), `processing_types` (those present in the training data), and,
per target, `metrics` (mean and standard deviation of MAE, RMSE and R2 for
the production model over the GroupKFold folds) and
`permutation_importance`.

### Demo limitations

- **Handbook/nominal values, not lab measurements.** Composition is a
  per-named-grade value (3,125 rows collapse to a few hundred unique
  compositions) and `Fe` is an exact computed balance, not an independent
  measurement. The app states this directly; treat predictions as typical
  values for a grade and processing condition, not a certified test report.
- **Phase fractions and the Fe-C diagram assume slow-cooled equilibrium**
  and do not represent martensite, bainite, a carburized case-to-core
  carbon gradient, or other quenched/tempered/carburized microstructures —
  that needs a CCT/TTT diagram and/or a diffusion model, which this project
  does not implement. The Phase Analysis tab warns explicitly when the
  selected processing type is `quenched_and_tempered` or `carburized`.
- **The recommender only returns grades already in the historical data**; it
  does not synthesize new compositions.
- **Silicon can distort predictions.** 72 of 73 hot-rolled training rows have
  Si = 0 (possibly "not reported"; unproven). Hot rolled, C 0.2, Mn 0.8 gives
  232 / 421 MPa (yield / tensile) at Si 0 and 445 / 796 at Si 0.25, above every
  comparable data row. Both apps warn for this case, but the model is unchanged.

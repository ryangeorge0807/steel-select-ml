"""FastAPI app exposing the SteelSelect prediction, phase and recommendation functions.

Run with `python -m uvicorn steelselect.api.main:app --port 8000`.
"""

from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

import steelselect
from steelselect.api.schemas import PhasesRequest, PredictRequest, RecommendRequest
from steelselect.ml.coverage import silicon_coverage_warning
from steelselect.ml.data import (
    PROCESSING_TYPE_COLUMN,
    PROCESSING_TYPE_DISPLAY_NAMES,
    add_processing_type_column,
    filter_plain_carbon_or_low_alloy,
    load_mendeley_steel_database,
)
from steelselect.ml.metadata import load_model_metadata
from steelselect.ml.prediction import load_mendeley_models, predict_mendeley_strength
from steelselect.phases import lever_rule as fe_c
from steelselect.recommend.carbon_equivalent import calculate_carbon_equivalent
from steelselect.recommend.search import search_compositions

PACKAGE_DIR = Path(steelselect.__file__).resolve().parent
DATA_RELATIVE_PATH = Path("data/raw/steel_database_labelled_clusters.xlsx")
# Source checkout (editable install): src/steelselect -> repository root.
# Otherwise fall back to the current directory.
ROOT_DIR = PACKAGE_DIR.parents[1] if (PACKAGE_DIR.parents[1] / DATA_RELATIVE_PATH).is_file() else Path.cwd()

NON_EQUILIBRIUM_PROCESSING_TYPES = {"quenched_and_tempered", "carburized"}
# Elements reported for a recommended grade: those in the carbon-equivalent formula, plus Si.
GRADE_ELEMENTS = ["C", "Mn", "Si", "Cr", "Ni", "Mo", "V", "Cu"]
TRAIN_HINT = "Run `python scripts/train_mendeley_models.py`."


def _diagram_lines() -> dict:
    """Fe-C boundaries as [carbon wt%, temperature C] points, as drawn by `phases.diagram`."""
    eutectoid = [fe_c.EUTECTOID_CARBON_PERCENT, fe_c.EUTECTOID_TEMPERATURE_C]
    return {
        "lines": {
            "a1": [
                [fe_c.MIN_MODEL_CARBON_PERCENT, fe_c.EUTECTOID_TEMPERATURE_C],
                [fe_c.MAX_MODEL_CARBON_PERCENT, fe_c.EUTECTOID_TEMPERATURE_C],
            ],
            "a3": [[fe_c.MIN_MODEL_CARBON_PERCENT, fe_c.A3_PURE_IRON_TEMPERATURE_C], eutectoid],
            "acm": [eutectoid, [fe_c.ACM_EUTECTIC_CARBON_PERCENT, fe_c.ACM_EUTECTIC_TEMPERATURE_C]],
        },
        "eutectoid": {"carbon": eutectoid[0], "temperature_celsius": eutectoid[1]},
        "x_range": [fe_c.MIN_MODEL_CARBON_PERCENT, fe_c.MAX_MODEL_CARBON_PERCENT],
        "y_range": [0.0, fe_c.ACM_EUTECTIC_TEMPERATURE_C + 50],
    }


def _or_none(value):
    return None if pd.isna(value) else value


def create_app(
    models_dir: Path = ROOT_DIR / "models",
    data_path: Path = ROOT_DIR / DATA_RELATIVE_PATH,
    web_dir: Path = PACKAGE_DIR / "web",
) -> FastAPI:
    """Build the app. Files are loaded on first use; failed loads are retried."""
    app = FastAPI(title="SteelSelect API")

    @lru_cache(maxsize=None)
    def read_metadata() -> dict:
        return load_model_metadata(models_dir)

    @lru_cache(maxsize=None)
    def read_models() -> dict:
        return load_mendeley_models(models_dir)

    @lru_cache(maxsize=None)
    def read_data() -> pd.DataFrame:
        data = filter_plain_carbon_or_low_alloy(load_mendeley_steel_database(data_path))
        return add_processing_type_column(data)

    def require(loader, what: str, hint: str):
        try:
            return loader()
        except Exception as exc:
            reason = "not found" if isinstance(exc, FileNotFoundError) else "could not be loaded"
            raise HTTPException(503, f"{what} {reason}. {hint}") from exc

    def metadata() -> dict:
        return require(read_metadata, "Model metadata", TRAIN_HINT)

    @app.exception_handler(RequestValidationError)
    def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # The default handler echoes the input, which fails to serialise for NaN.
        detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    @app.get("/api/meta")
    def meta() -> dict:
        info = metadata()
        return {
            "data_source": info["data_source"],
            "n_rows": info["n_rows"],
            "n_unique_compositions": info["n_unique_compositions"],
            "processing_types": [
                {"id": t, "name": PROCESSING_TYPE_DISPLAY_NAMES[t]} for t in info["processing_types"]
            ],
            "training_ranges": info["training_ranges"],
            "metrics": info["metrics"],
            "permutation_importance": info["permutation_importance"],
        }

    @app.get("/api/importance")
    def importance() -> dict:
        return metadata()["permutation_importance"]

    @app.post("/api/predict")
    def predict(request: PredictRequest) -> dict:
        info = metadata()
        models = require(read_models, "Trained models", TRAIN_HINT)
        composition = request.composition.model_dump()
        route = request.processing_type
        prediction = predict_mendeley_strength(models, composition, processing_type=route)

        warnings = []
        for element, limits in info["training_ranges"].items():
            value, low, high = composition[element], limits["min"], limits["max"]
            if not low <= value <= high:
                warnings.append(
                    {
                        "field": element,
                        "value": value,
                        "min": low,
                        "max": high,
                        "message": f"{element} = {value:g} wt% is outside the training range "
                        f"{low:g}-{high:g} wt%; the prediction is an extrapolation.",
                    }
                )
        if route not in info["processing_types"]:
            warnings.append(
                {
                    "field": "processing_type",
                    "value": route,
                    "min": None,
                    "max": None,
                    "message": f"No training data for '{PROCESSING_TYPE_DISPLAY_NAMES[route]}'.",
                }
            )

        silicon = composition["Si"]
        if silicon > 0:
            # A missing dataset must not block prediction, but say the check did not run.
            try:
                message = silicon_coverage_warning(read_data(), silicon, route)
            except Exception:
                message = "Si coverage could not be checked: the dataset could not be loaded."
            if message:
                warnings.append(
                    {"field": "Si", "value": silicon, "min": None, "max": None, "message": message}
                )

        return {
            "yield_strength_mpa": prediction["yield_strength_mpa"],
            "tensile_strength_mpa": prediction["tensile_strength_mpa"],
            "typical_error_mpa": {
                "yield_strength_mpa": info["metrics"]["yield_strength_mpa"]["mae_mean"],
                "tensile_strength_mpa": info["metrics"]["tensile_strength_mpa"]["mae_mean"],
            },
            "carbon_equivalent": calculate_carbon_equivalent(composition),
            "warnings": warnings,
        }

    @app.post("/api/phases")
    def phases(request: PhasesRequest) -> dict:
        carbon, temperature = request.carbon, request.temperature_celsius
        microconstituents, working = fe_c.calculate_microconstituent_fractions(carbon)
        warning = None
        if request.processing_type in NON_EQUILIBRIUM_PROCESSING_TYPES:
            warning = (
                f"'{PROCESSING_TYPE_DISPLAY_NAMES[request.processing_type]}' is not an equilibrium "
                "route: these slow-cooled fractions do not describe its actual microstructure."
            )
        return {
            "carbon": carbon,
            "temperature_celsius": temperature,
            "phase_fractions": fe_c.calculate_phase_fractions(carbon, temperature),
            "microconstituents": microconstituents,
            "working": working,
            "diagram": _diagram_lines(),
            "warning": warning,
        }

    @app.post("/api/recommend")
    def recommend(request: RecommendRequest) -> dict:
        data = require(read_data, "Dataset", f"Expected {DATA_RELATIVE_PATH.as_posix()}.")
        if request.allowed_routes is not None:
            data = data[data[PROCESSING_TYPE_COLUMN].isin(request.allowed_routes)]
        ranges = {} if request.max_carbon is None else {"C": (0.0, request.max_carbon)}
        # search_compositions returns only display columns, so carry the row
        # label through "name" to look up the full rows afterwards.
        matches = search_compositions(
            data.assign(name=data.index),
            target_strengths_mpa={
                "yield_strength_mpa": request.min_yield_mpa,
                "tensile_strength_mpa": request.min_tensile_mpa,
            },
            composition_ranges=ranges,
            max_results=len(data),
        )
        rows = data.loc[matches["name"].tolist()].sort_index()
        rows = rows.assign(
            carbon_equivalent=[calculate_carbon_equivalent(r) for r in rows.to_dict("records")]
        )
        if request.max_carbon_equivalent is not None:
            rows = rows[rows["carbon_equivalent"] <= request.max_carbon_equivalent]

        # One entry per grade and route: the first qualifying record in the dataset.
        keys = ["name", PROCESSING_TYPE_COLUMN]
        counts = rows.groupby(keys).size()
        grades = rows.sort_values(["carbon_equivalent", "name"], kind="stable").drop_duplicates(keys)
        results = [
            {
                "name": row["name"],
                "processing_type": row[PROCESSING_TYPE_COLUMN],
                "processing_type_name": PROCESSING_TYPE_DISPLAY_NAMES[row[PROCESSING_TYPE_COLUMN]],
                "processing_condition": _or_none(row["processing_condition"]),
                "carbon_equivalent": row["carbon_equivalent"],
                "composition": {element: row[element] for element in GRADE_ELEMENTS},
                "yield_strength_mpa": row["yield_strength_mpa"],
                "tensile_strength_mpa": row["tensile_strength_mpa"],
                "ductility_percent": _or_none(row["ductility_percent"]),
                "matching_records": int(counts[(row["name"], row[PROCESSING_TYPE_COLUMN])]),
            }
            for row in grades.head(request.limit).to_dict("records")
        ]
        return {"total_matches": len(grades), "results": results}

    # Mounted last so that the API routes take precedence.
    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app


app = create_app()

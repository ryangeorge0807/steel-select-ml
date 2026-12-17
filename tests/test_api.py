"""Tests for the FastAPI app. Models are trained on synthetic data into a tmp dir."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from steelselect.api.main import create_app
from steelselect.ml.data import (
    add_processing_type_column,
    filter_plain_carbon_or_low_alloy,
    load_mendeley_steel_database,
)
from steelselect.ml.metadata import build_model_metadata, save_model_metadata
from steelselect.ml.training import (
    compute_permutation_importance,
    evaluate_mendeley_strength_models,
    save_mendeley_models,
    train_mendeley_strength_model,
)
from test_mendeley_training import _synthetic_mendeley_data

TARGETS = ["yield_strength_mpa", "tensile_strength_mpa"]
DATA_PATH = Path(__file__).resolve().parents[1] / "data/raw/steel_database_labelled_clusters.xlsx"


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("models")
    data = _synthetic_mendeley_data()
    save_mendeley_models(*(train_mendeley_strength_model(data, t) for t in TARGETS), models_dir=path)
    results = {t: evaluate_mendeley_strength_models(data, t) for t in TARGETS}
    importances = {t: compute_permutation_importance(data, t, n_repeats=2) for t in TARGETS}
    save_model_metadata(build_model_metadata(data, results, importances, "synthetic"), path)
    return path


@pytest.fixture(scope="module")
def client(models_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(models_dir=models_dir, web_dir=tmp_path_factory.mktemp("none") / "web"))


def test_meta_and_importance(client: TestClient) -> None:
    meta = client.get("/api/meta").json()
    assert {"id": "quenched_and_tempered", "name": "Quenched & tempered"} in meta["processing_types"]
    assert "C" in meta["training_ranges"] and "P" not in meta["training_ranges"]
    assert "mae_std" in meta["metrics"]["yield_strength_mpa"]
    assert client.get("/api/importance").json() == meta["permutation_importance"]


def test_predict(client: TestClient) -> None:
    body = {"composition": {"C": 0.3, "Mn": 0.8}, "processing_type": "annealed"}
    result = client.post("/api/predict", json=body).json()
    assert 0 < result["yield_strength_mpa"] <= result["tensile_strength_mpa"]
    assert result["typical_error_mpa"]["tensile_strength_mpa"] >= 0
    assert result["carbon_equivalent"] == pytest.approx(0.3 + 0.8 / 6)

    body["composition"]["C"] = 50
    warnings = client.post("/api/predict", json=body).json()["warnings"]
    assert "C" in [w["field"] for w in warnings]


@pytest.mark.parametrize(
    ("route", "silicon", "warns"),
    [("hot_rolled", 0.25, True), ("hot_rolled", 0.0, False), ("normalized", 0.25, False)],
)
def test_predict_silicon_coverage_warning(
    client: TestClient, route: str, silicon: float, warns: bool
) -> None:
    body = {"composition": {"C": 0.2, "Mn": 0.8, "Si": silicon}, "processing_type": route}
    warnings = client.post("/api/predict", json=body).json()["warnings"]
    messages = [w["message"] for w in warnings if w["field"] == "Si" and "training rows" in w["message"]]
    assert bool(messages) is warns
    if warns:
        data = add_processing_type_column(
            filter_plain_carbon_or_low_alloy(load_mendeley_steel_database(DATA_PATH))
        )
        rows = data[data["processing_type"] == route]
        assert f"only {(rows['Si'] > 0).sum()} of {len(rows)} " in messages[0]


@pytest.mark.parametrize(
    "content",
    [
        '{"composition": {"C": -1}, "processing_type": "annealed"}',
        '{"composition": {"C": NaN}, "processing_type": "annealed"}',
        '{"composition": {"C": 0.2, "P": 0.02}, "processing_type": "annealed"}',
        '{"composition": {"C": 0.2}, "processing_type": "forged"}',
    ],
)
def test_predict_rejects_bad_input(client: TestClient, content: str) -> None:
    response = client.post("/api/predict", content=content, headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"]


def test_phases(client: TestClient) -> None:
    result = client.post("/api/phases", json={"carbon": 0.4}).json()
    assert sum(result["phase_fractions"].values()) == pytest.approx(1)
    assert sum(result["microconstituents"].values()) == pytest.approx(1)
    assert result["working"] and result["warning"] is None
    assert result["diagram"]["lines"]["a3"] == [[0.0, 912.0], [0.76, 727.0]]

    carburized = client.post("/api/phases", json={"carbon": 0.2, "processing_type": "carburized"})
    assert "Carburized" in carburized.json()["warning"]
    assert client.post("/api/phases", json={"carbon": 3}).status_code == 422


def test_recommend(client: TestClient) -> None:
    body = {
        "min_yield_mpa": 500,
        "min_tensile_mpa": 700,
        "max_carbon": 0.4,
        "max_carbon_equivalent": 0.8,
        "allowed_routes": ["quenched_and_tempered"],
    }
    result = client.post("/api/recommend", json=body).json()
    rows = result["results"]
    assert rows and result["total_matches"] >= len(rows)
    assert [r["carbon_equivalent"] for r in rows] == sorted(r["carbon_equivalent"] for r in rows)
    for row in rows:
        assert row["yield_strength_mpa"] >= 500 and row["tensile_strength_mpa"] >= 700
        assert row["composition"]["C"] <= 0.4 and row["carbon_equivalent"] <= 0.8
        assert row["processing_type"] == "quenched_and_tempered"

    empty = client.post("/api/recommend", json={"min_yield_mpa": 1e6}).json()
    assert empty == {"total_matches": 0, "results": []}


def test_missing_files_give_503(tmp_path: Path) -> None:
    client = TestClient(create_app(models_dir=tmp_path, data_path=tmp_path / "none.xlsx"))
    body = {"composition": {"C": 0.3}, "processing_type": "annealed"}
    for response in [
        client.get("/api/meta"),
        client.get("/api/importance"),
        client.post("/api/predict", json=body),
        client.post("/api/recommend", json={}),
    ]:
        assert response.status_code == 503
        assert "not found" in response.json()["detail"]
    assert client.post("/api/phases", json={"carbon": 0.4}).status_code == 200


def test_web_directory_served_at_root(models_dir: Path, tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<h1>hi</h1>", encoding="utf-8")
    client = TestClient(create_app(models_dir=models_dir, web_dir=tmp_path))
    assert "<h1>hi</h1>" in client.get("/").text
    assert client.get("/api/meta").status_code == 200

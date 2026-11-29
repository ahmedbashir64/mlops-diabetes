"""API tests: valid requests, malformed input, error responses, metrics."""
import pytest

from tests.conftest import needs_models

pytestmark = needs_models


@pytest.fixture(scope="module")
def client():
    from src.serving.app import app
    return app.test_client()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json["status"] == "healthy"
    assert "X-Model-Version" in r.headers


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200 and r.json["ann"]["layers"] == [9, 20, 16, 12, 3]


def test_clusters(client):
    r = client.get("/api/v1/clusters")
    assert r.status_code == 200 and len(r.json["clusters"]) == r.json["k"]


def test_analyze_valid(client):
    r = client.get("/api/v1/analyze?cluster_id=0")
    assert r.status_code == 200 and 0 < len(r.json["recommendations"]) <= 5


@pytest.mark.parametrize("qs,code", [("", 400), ("?cluster_id=abc", 400), ("?cluster_id=99", 404)])
def test_analyze_errors(client, qs, code):
    assert client.get(f"/api/v1/analyze{qs}").status_code == code


def test_predict_valid(client, sample_patient):
    r = client.post("/api/v1/predict", json=sample_patient)
    assert r.status_code == 200
    p = r.json["predictions"][0]
    assert p["readmission_risk"] in {"Low Risk", "Medium Risk", "High Risk"}
    assert abs(sum(p["risk_probabilities"].values()) - 1) < 1e-3


def test_predict_alias_and_batch(client, sample_patient):
    r = client.post("/predict", json={"patients": [sample_patient, sample_patient]})
    assert r.status_code == 200 and len(r.json["predictions"]) == 2


def test_predict_missing_field(client, sample_patient):
    bad = {k: v for k, v in sample_patient.items() if k != "age"}
    assert client.post("/api/v1/predict", json=bad).status_code == 422


def test_predict_invalid_values(client, sample_patient):
    r = client.post("/api/v1/predict", json={**sample_patient, "num_medications": -1, "insulin": "Lots"})
    assert r.status_code == 422 and len(r.json["details"]["0"]) == 2


def test_predict_not_json(client):
    assert client.post("/api/v1/predict", data="x", content_type="text/plain").status_code == 400


def test_predict_batch_limit(client, sample_patient):
    assert client.post("/predict", json=[sample_patient] * 101).status_code == 413


def test_unknown_route_and_method(client):
    assert client.get("/nope").status_code == 404
    assert client.get("/predict").status_code == 405


def test_metrics_exposed(client, sample_patient):
    client.post("/api/v1/predict", json=sample_patient)
    body = client.get("/metrics").get_data(as_text=True)
    for name in ("api_requests_total", "api_request_latency_seconds", "model_predictions_total",
                 "data_quality_failures_total", "model_info"):
        assert name in body

"""Integration tests: raw data -> preprocessing -> trained models -> prediction, and
training/serving consistency (no skew between batch features and API features)."""
import pandas as pd

from src.features.preprocessing import ANN_FEATURES, CLUSTERING_FEATURES, MED_COLUMNS, REQUIRED_INPUTS, clean, engineer
from tests.conftest import MODEL_DIR, needs_data, needs_models


@needs_data
@needs_models
def test_raw_rows_flow_through_models(raw_sample):
    from src.serving.model_loader import load_bundle
    b = load_bundle(MODEL_DIR)
    f = engineer(clean(raw_sample))
    assert len(b.cluster_model.predict(f[CLUSTERING_FEATURES])) == len(f)
    assert b.ann_model.predict_proba(f[ANN_FEATURES]).shape == (len(f), 3)


@needs_data
def test_no_training_serving_skew(raw_sample):
    """Features computed in batch (training) == features computed from an API-style payload."""
    batch = engineer(clean(raw_sample)).head(200)
    payloads = batch[REQUIRED_INPUTS + MED_COLUMNS].to_dict(orient="records")
    online = engineer(pd.DataFrame(payloads))
    cols = ANN_FEATURES + CLUSTERING_FEATURES
    pd.testing.assert_frame_equal(batch[cols].reset_index(drop=True), online[cols], check_dtype=False)


@needs_data
@needs_models
def test_api_matches_batch_prediction(raw_sample):
    from src.serving.app import app
    from src.serving.model_loader import load_bundle
    b = load_bundle(MODEL_DIR)
    row = engineer(clean(raw_sample)).iloc[[0]]
    expected_cluster = int(b.cluster_model.predict(row[CLUSTERING_FEATURES])[0])
    payload = row[REQUIRED_INPUTS + MED_COLUMNS].iloc[0].to_dict()
    payload = {k: (v.item() if hasattr(v, "item") else v) for k, v in payload.items()}
    r = app.test_client().post("/api/v1/predict", json=payload)
    assert r.status_code == 200 and r.json["predictions"][0]["cluster_id"] == expected_cluster

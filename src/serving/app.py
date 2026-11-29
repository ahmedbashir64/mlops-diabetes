"""Diabetic Patient Recommendation System - Flask REST API.

Original Cloud Run endpoints:  GET /health, GET /api/v1/clusters, GET /api/v1/analyze?cluster_id=
MLOps endpoints:               GET /model-info, POST /api/v1/predict (alias POST /predict), GET /metrics
"""
import logging
import os
import time

import pandas as pd
from flask import Flask, Response, g, jsonify, request
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from werkzeug.exceptions import HTTPException

from src.features.preprocessing import (
    AGE_MAP,
    ANN_FEATURES,
    CLUSTERING_FEATURES,
    MED_COLUMNS,
    NUMERIC_INPUTS,
    REQUIRED_INPUTS,
    RISK_LABELS,
    engineer,
)
from src.monitoring.metrics import DATA_QUALITY_FAILURES, FEATURE_VALUE, LATENCY, MODEL_INFO, PREDICTIONS, REQUESTS
from src.serving.model_loader import load_bundle

TOP_N = int(os.getenv("TOP_N_RECOMMENDATIONS", "5"))
VALID_DOSES = {"No", "Up", "Down", "Steady"}
MAX_BATCH = int(os.getenv("MAX_BATCH_SIZE", "100"))

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("api")

bundle = load_bundle()
MODEL_INFO.labels(model_version=bundle.version).set(1)
PROFILES, RECS = bundle.profiles, bundle.recommendations

app = Flask(__name__)
app.json.sort_keys = False


@app.before_request
def _start_timer():
    g.start = time.perf_counter()


@app.after_request
def _record(resp):
    endpoint = request.url_rule.rule if request.url_rule else "unmatched"
    if endpoint != "/metrics":
        LATENCY.labels(endpoint=endpoint).observe(time.perf_counter() - g.start)
        REQUESTS.labels(method=request.method, endpoint=endpoint, status=resp.status_code).inc()
    resp.headers["X-Model-Version"] = bundle.version
    return resp


def validate(rec: dict) -> list[str]:
    errors = [f"missing field: {k}" for k in REQUIRED_INPUTS if k not in rec]
    if "age" in rec and rec["age"] not in AGE_MAP and rec["age"] != "[90-100)":
        errors.append("age must be a bracket like '[60-70)'")
    if "gender" in rec and rec["gender"] not in ("Male", "Female"):
        errors.append("gender must be 'Male' or 'Female'")
    for k in NUMERIC_INPUTS:
        if k in rec:
            try:
                v = float(rec[k])
                if v < 0 or v > 1000:
                    errors.append(f"{k} must be between 0 and 1000")
            except (TypeError, ValueError):
                errors.append(f"{k} must be numeric")
    for m in MED_COLUMNS:
        if m in rec and rec[m] not in VALID_DOSES:
            errors.append(f"{m} must be one of {sorted(VALID_DOSES)}")
    return errors


@app.get("/health")
def health():
    return jsonify(status="healthy", service="diabetic-patient-recommendation-system",
                   model_version=bundle.version, models_loaded=True)


@app.get("/model-info")
def model_info():
    a = bundle.artifacts
    return jsonify(model_name=a["model_name"], model_version=a["model_version"],
                   mlflow_run_id=a.get("mlflow_run_id"), git_commit=a.get("git_commit"),
                   dataset=a["dataset"], metrics=a.get("metrics"),
                   clustering=a["clustering"], ann=a["ann"])


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


@app.get("/api/v1/clusters")
def clusters():
    c = bundle.artifacts["clustering"]
    return jsonify(algorithm=c["best_algorithm"], k=c["k"], silhouette=c["silhouette"],
                   clusters=[PROFILES[i] for i in sorted(PROFILES)])


@app.get("/api/v1/analyze")
def analyze():
    raw = request.args.get("cluster_id")
    if raw is None:
        return jsonify(error="query parameter 'cluster_id' is required"), 400
    try:
        cid = int(raw)
    except ValueError:
        return jsonify(error="cluster_id must be an integer"), 400
    if cid not in PROFILES:
        return jsonify(error=f"cluster_id {cid} not found", valid_ids=sorted(PROFILES)), 404
    return jsonify(cluster=PROFILES[cid], recommendations=RECS[cid][:TOP_N],
                   scoring="risk_adjusted_score = base_success_rate x (1 - (avg_ann_risk / 2) x 0.3)")


@app.post("/api/v1/predict")
@app.post("/predict")
def predict():
    body = request.get_json(silent=True)
    if body is None:
        DATA_QUALITY_FAILURES.labels(reason="not_json").inc()
        return jsonify(error="request body must be JSON"), 400
    records = body if isinstance(body, list) else body.get("patients", [body])
    if not records or not all(isinstance(r, dict) for r in records):
        DATA_QUALITY_FAILURES.labels(reason="bad_shape").inc()
        return jsonify(error="expected a patient object or a list of patient objects"), 400
    if len(records) > MAX_BATCH:
        DATA_QUALITY_FAILURES.labels(reason="batch_too_large").inc()
        return jsonify(error=f"batch size {len(records)} exceeds limit {MAX_BATCH}"), 413
    errors = {i: e for i, r in enumerate(records) if (e := validate(r))}
    if errors:
        DATA_QUALITY_FAILURES.labels(reason="validation").inc()
        return jsonify(error="validation failed", details=errors), 422

    feats = engineer(pd.DataFrame(records))
    cluster_ids = bundle.cluster_model.predict(feats[CLUSTERING_FEATURES])
    probs = bundle.ann_model.predict_proba(feats[ANN_FEATURES])
    classes = bundle.ann_model.classes_
    out = []
    for cid, p, (_, row) in zip(cluster_ids, probs, feats.iterrows(), strict=False):
        cid, risk = int(cid), RISK_LABELS[int(classes[p.argmax()])]
        PREDICTIONS.labels(model_version=bundle.version, cluster_id=cid, risk=risk).inc()
        for f in ("severity_score", "utilization_score", "medication_complexity", "age_numeric"):
            FEATURE_VALUE.labels(feature=f).observe(float(row[f]))
        out.append({
            "cluster_id": cid,
            "cluster_name": PROFILES[cid]["name"],
            "readmission_risk": risk,
            "risk_probabilities": {RISK_LABELS[int(c)]: round(float(v), 4) for c, v in zip(classes, p, strict=False)},
            "engineered_scores": {k: round(float(row[k]), 2)
                                  for k in ("severity_score", "utilization_score", "medication_complexity")},
            "recommended_medications": RECS[cid][:TOP_N],
        })
    log.info("predict n=%d model_version=%s", len(out), bundle.version)   # never log patient fields
    return jsonify(model_version=bundle.version, predictions=out)


@app.errorhandler(404)
def not_found(_):
    return jsonify(error="not found"), 404


@app.errorhandler(405)
def method_not_allowed(_):
    return jsonify(error="method not allowed"), 405


@app.errorhandler(Exception)
def unhandled(e):
    if isinstance(e, HTTPException):
        return jsonify(error=e.description), e.code
    log.exception("unhandled error")
    return jsonify(error="internal server error"), 500


if __name__ == "__main__":
    # dev server only; production runs gunicorn (see docker/Dockerfile.api)
    app.run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", 8080)))

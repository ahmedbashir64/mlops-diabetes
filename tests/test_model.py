"""Model tests: output shape/validity, metric thresholds, quality-gate logic, regression."""
import json

import numpy as np
import pandas as pd
import pytest

from src.config import load_params
from src.features.preprocessing import ANN_FEATURES, CLUSTERING_FEATURES, engineer
from src.models.evaluate import check_gates
from src.models.spark_gmm import SparkGaussianMixture
from tests.conftest import MODEL_DIR, needs_models

GATES = load_params()["gates"]


def test_gates_pass_on_good_metrics():
    m = {"ann_accuracy": 0.6, "ann_weighted_f1": 0.55, "silhouette": 0.8, "spark_agreement": 1.0,
         "min_cluster_share_pct": 5}
    assert check_gates(m, GATES)["passed"]


def test_gates_block_on_low_accuracy():
    m = {"ann_accuracy": 0.40, "ann_weighted_f1": 0.55, "silhouette": 0.8, "spark_agreement": 1.0,
         "min_cluster_share_pct": 5}
    assert not check_gates(m, GATES)["passed"]


def test_warning_gate_never_blocks():
    m = {"ann_accuracy": 0.6, "ann_weighted_f1": 0.55, "silhouette": 0.8, "spark_agreement": 1.0,
         "min_cluster_share_pct": 0.1}
    r = check_gates(m, GATES)
    assert r["passed"] and any(w["status"] == "fail" for w in r["warning"])


def test_missing_metric_is_skipped():
    m = {"ann_accuracy": 0.6, "ann_weighted_f1": 0.55, "silhouette": 0.8, "min_cluster_share_pct": 5}
    assert check_gates(m, GATES)["passed"]


def test_spark_gmm_handles_singular_covariance():
    cov = np.diag([1.0, 1.0, 0.0])                    # singular, like Spark's real export
    gmm = SparkGaussianMixture([0.5, 0.5], [[0, 0, 0], [5, 5, 0]], [cov, cov])
    X = np.array([[0.1, -0.2, 0.0], [4.9, 5.2, 0.0]])
    assert gmm.predict(X).tolist() == [0, 1]
    assert np.allclose(gmm.predict_proba(X).sum(axis=1), 1.0)


@needs_models
def test_trained_models_output_valid_predictions(sample_patient):
    from src.serving.model_loader import load_bundle
    b = load_bundle(MODEL_DIR)
    f = engineer(pd.DataFrame([sample_patient] * 3))
    clusters = b.cluster_model.predict(f[CLUSTERING_FEATURES])
    proba = b.ann_model.predict_proba(f[ANN_FEATURES])
    assert clusters.shape == (3,) and set(clusters) <= set(b.profiles)
    assert proba.shape == (3, 3) and np.allclose(proba.sum(axis=1), 1.0)


@needs_models
def test_regression_metrics_not_below_report_baseline():
    """Report baseline: ANN 56.5% accuracy. Allow 1.5 pts tolerance before failing."""
    m = json.loads((MODEL_DIR / "artifacts.json").read_text())["metrics"]
    assert m["ann_accuracy"] >= 0.55
    assert m["silhouette"] >= GATES["blocking"]["min_silhouette"]


@needs_models
def test_recommendations_ranked_and_supported():
    a = json.loads((MODEL_DIR / "artifacts.json").read_text())
    for recs in a["recommendations"].values():
        scores = [r["risk_adjusted_score"] for r in recs]
        assert scores == sorted(scores, reverse=True)
        assert all(r["users"] >= 10 for r in recs)
        assert all(r["risk_adjusted_score"] == pytest.approx(
            r["base_success_rate"] * (1 - (r["avg_ann_risk"] / 2) * 0.3), abs=0.02) for r in recs)



@pytest.mark.parametrize("margin,expect_stable", [(2.0, True), (1.0, False)])
def test_spark_gmm_stable_when_eigenvalue_sits_on_rank_threshold(margin, expect_stable):
    """Regression: an eigenvalue at ~tol flipped keep/drop between CPUs (99.05% vs 100% agreement
    with Spark on GitHub runners). With the margin, predictions must not depend on which side of
    tol the eigenvalue lands; the strict Spark rule (margin=1.0) is shown to be unstable."""
    tol = np.finfo(float).eps * 1.0 * 3
    X = np.array([[1.2, 0, 0], [1.5, 0.3, 0], [0.2, 0, 0], [2.0, 0, 0]])
    preds = []
    for factor in (0.98, 1.02, 1.5):                 # same covariance up to LAPACK-level noise
        cov0 = np.diag([1.0, 1.0, tol * factor])
        gmm = SparkGaussianMixture([0.5, 0.5], [[0, 0, 0], [2, 0, 0]], [cov0, np.eye(3)],
                                   rank_tol_margin=margin)
        preds.append(gmm.predict(X).tolist())
    assert (preds[0] == preds[1] == preds[2]) is expect_stable

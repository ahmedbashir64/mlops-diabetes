"""Training: clustering -> ANN readmission risk -> per-cluster medication recommendations.
Every run is tracked in MLflow (params, metrics, artifacts, git commit, data hash).

Run:  python -m src.models.train
MLflow: set MLFLOW_TRACKING_URI (+ MLFLOW_TRACKING_USERNAME / PASSWORD for DagsHub);
        defaults to ./mlruns when unset.
"""
import hashlib
import json
import os
import subprocess  # nosec B404
import sys
import time

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODEL_DIR, ROOT, load_params
from src.features.preprocessing import (
    ACTIVE_DOSES,
    ANN_FEATURES,
    CLUSTERING_FEATURES,
    ID_COLUMNS,
    MED_COLUMNS,
    RISK_LABELS,
    profile_name,
)
from src.models.clustering import load_spark_clusters, sklearn_cluster_search

MODEL_NAME = "diabetic-patient-recommendation-system"


def file_md5(path) -> str:
    h = hashlib.md5(usedforsecurity=False)  # data fingerprint, same hash DVC uses
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        cmd = ["git", "rev-parse", "HEAD"]
        return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()  # nosec B603 B607
    except Exception:
        return os.getenv("GITHUB_SHA", "unknown")


def build_ann(cfg: dict) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("mlp", MLPClassifier(hidden_layer_sizes=tuple(cfg["hidden_layers"]), activation=cfg["activation"],
                              solver=cfg["solver"], max_iter=cfg["max_iter"], random_state=cfg["seed"])),
    ])


def cluster_profiles(df: pd.DataFrame) -> dict:
    profiles = {}
    for cid in sorted(df["cluster"].unique()):
        c = df[df["cluster"] == cid]
        rate = float((c["readmitted"] == "<30").mean() * 100)
        profiles[int(cid)] = {
            "cluster_id": int(cid),
            "name": profile_name(c["age_numeric"].mean(), c["severity_score"].mean(), rate),
            "patient_count": int(len(c)),
            "patient_share_pct": round(len(c) / len(df) * 100, 2),
            "avg_age": round(float(c["age_numeric"].mean()), 1),
            "avg_severity": round(float(c["severity_score"].mean()), 2),
            "avg_utilization": round(float(c["utilization_score"].mean()), 2),
            "avg_medication_complexity": round(float(c["medication_complexity"].mean()), 2),
            "readmit_30_rate_pct": round(rate, 2),
        }
    return profiles


def recommendations(df: pd.DataFrame, min_users: int) -> dict:
    """Notebook cell 9: adjusted = base_success_rate * (1 - (avg_ann_risk / 2) * 0.3)."""
    dedup = df.drop(columns=ID_COLUMNS, errors="ignore").drop_duplicates()   # notebook used .distinct()
    recs = {}
    for cid in sorted(dedup["cluster"].unique()):
        cd, items = dedup[dedup["cluster"] == cid], []
        for med in MED_COLUMNS:
            users = cd[cd[med].isin(ACTIVE_DOSES)]
            if len(users) >= min_users:
                success = float((users["readmitted"] != "<30").mean() * 100)
                risk = float(users["ann_risk_prediction"].mean())
                items.append({"medication": med, "users": int(len(users)),
                              "base_success_rate": round(success, 2), "avg_ann_risk": round(risk, 4),
                              "risk_adjusted_score": round(success * (1.0 - (risk / 2.0) * 0.3), 2)})
        recs[int(cid)] = sorted(items, key=lambda r: r["risk_adjusted_score"], reverse=True)
    return recs


def main() -> int:
    params = load_params()
    data_path = ROOT / params["data"]["processed_path"]
    df = pd.read_parquet(data_path)
    version = os.getenv("MODEL_VERSION", time.strftime("%Y.%m.%d-%H%M"))
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "diabetes-recommendation"))

    with mlflow.start_run(run_name=f"train-{version}") as run:
        t0 = time.time()
        mlflow.set_tags({"git_commit": git_commit(), "data_md5": file_md5(data_path),
                         "raw_data_md5": file_md5(ROOT / params["data"]["raw_path"]),
                         "model_version": version})
        mlflow.log_params({"n_rows": len(df), **{f"ann.{k}": v for k, v in params["ann"].items()},
                           "clustering.use_spark_export": params["clustering"]["use_spark_export"],
                           "recommendations.min_users": params["recommendations"]["min_users"]})

        # 1. clustering
        c = params["clustering"]
        if c["use_spark_export"] and (MODEL_DIR / "spark_clusters.npz").exists():
            cluster_pipe, cinfo = load_spark_clusters(df)
        else:
            cluster_pipe, cinfo = sklearn_cluster_search(df, c["algorithms"], c["k_values"],
                                                         c["silhouette_sample"])
        df["cluster"] = cluster_pipe.predict(df[CLUSTERING_FEATURES])
        print(f"Clustering: {cinfo['best_algorithm']} k={cinfo['k']} silhouette={cinfo['silhouette']}"
              f" spark_agreement={cinfo.get('spark_agreement')}")
        for r in cinfo["comparison"]:
            mlflow.log_metric(f"silhouette_{r['algorithm']}_k{r['k']}", r["silhouette"])

        # 2. ANN
        a = params["ann"]
        X_tr, X_te, y_tr, y_te = train_test_split(df[ANN_FEATURES], df["readmission_risk"],
                                                  test_size=a["test_size"], random_state=a["seed"])
        ann = build_ann(a).fit(X_tr, y_tr)
        pred = ann.predict(X_te)
        acc = float(accuracy_score(y_te, pred))
        f1 = float(f1_score(y_te, pred, average="weighted"))
        print(f"ANN accuracy={acc:.4f} weighted_f1={f1:.4f}")
        df["ann_risk_prediction"] = ann.predict(df[ANN_FEATURES])

        # 3. profiles + recommendations
        profiles = cluster_profiles(df)
        recs = recommendations(df, params["recommendations"]["min_users"])

        metrics = {"ann_accuracy": round(acc, 4), "ann_weighted_f1": round(f1, 4),
                   "silhouette": cinfo["silhouette"], "n_clusters": cinfo["k"],
                   "min_cluster_share_pct": min(p["patient_share_pct"] for p in profiles.values()),
                   "train_seconds": round(time.time() - t0, 1)}
        if "spark_agreement" in cinfo:
            metrics["spark_agreement"] = cinfo["spark_agreement"]
        mlflow.log_metrics(metrics)

        artifacts = {
            "model_name": MODEL_NAME, "model_version": version, "mlflow_run_id": run.info.run_id,
            "git_commit": git_commit(),
            "dataset": {"source": "UCI Diabetes 130-US Hospitals 1999-2008", "records_after_cleaning": len(df),
                        "processed_md5": file_md5(data_path)},
            "clustering": {**cinfo, "features": CLUSTERING_FEATURES},
            "ann": {"layers": [len(ANN_FEATURES), *a["hidden_layers"], 3], "accuracy": round(acc, 4),
                    "weighted_f1": round(f1, 4), "features": ANN_FEATURES,
                    "risk_distribution": df["ann_risk_prediction"].map(RISK_LABELS).value_counts().to_dict()},
            "metrics": metrics,
            "cluster_profiles": profiles,
            "recommendations": recs,
        }
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(cluster_pipe, MODEL_DIR / "cluster_model.joblib")
        joblib.dump(ann, MODEL_DIR / "ann_model.joblib")
        (MODEL_DIR / "artifacts.json").write_text(json.dumps(artifacts, indent=2))
        (MODEL_DIR / "classification_report.txt").write_text(
            classification_report(y_te, pred, target_names=list(RISK_LABELS.values()), zero_division=0))
        for f in ["cluster_model.joblib", "ann_model.joblib", "artifacts.json", "classification_report.txt"]:
            mlflow.log_artifact(str(MODEL_DIR / f), artifact_path="model")
        print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

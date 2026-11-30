"""Hyperparameter tuning for the ANN readmission-risk model, tracked in MLflow.

Each configuration is a nested MLflow run (params, metrics, duration) under one parent
run; the best configuration by weighted F1 is reported and written to reports/tuning.json.
A stratified subsample keeps the search fast enough for CI/demo; the winning
configuration can then be copied into configs/params.yaml and trained on the full data.

Run:  python -m src.models.tune [--sample 0.3]
"""
import argparse
import json
import os
import sys
import time

import mlflow
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from src.config import REPORTS_DIR, ROOT, load_params
from src.features.preprocessing import ANN_FEATURES
from src.models.train import build_ann, git_commit

SEARCH_SPACE = [
    {"hidden_layers": [20, 16, 12], "activation": "logistic", "max_iter": 400},   # report baseline
    {"hidden_layers": [32, 16], "activation": "logistic", "max_iter": 400},
    {"hidden_layers": [64, 32], "activation": "relu", "max_iter": 300},
    {"hidden_layers": [16], "activation": "relu", "max_iter": 300},
    {"hidden_layers": [32, 32, 16], "activation": "tanh", "max_iter": 300},
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=float, default=0.3)
    args = ap.parse_args()
    params = load_params()
    base = params["ann"]
    df = pd.read_parquet(ROOT / params["data"]["processed_path"])
    df, _ = train_test_split(df, train_size=args.sample, stratify=df["readmission_risk"], random_state=base["seed"])
    X_tr, X_te, y_tr, y_te = train_test_split(df[ANN_FEATURES], df["readmission_risk"],
                                              test_size=base["test_size"], stratify=df["readmission_risk"],
                                              random_state=base["seed"])
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "diabetes-recommendation"))
    results = []
    with mlflow.start_run(run_name="ann-tuning") as parent:
        mlflow.set_tags({"git_commit": git_commit(), "stage": "tuning"})
        mlflow.log_params({"n_configs": len(SEARCH_SPACE), "sample_fraction": args.sample, "n_rows": len(df)})
        for i, cfg in enumerate(SEARCH_SPACE):
            with mlflow.start_run(run_name=f"ann-cfg-{i}", nested=True):
                t0 = time.time()
                model = build_ann({**base, **cfg}).fit(X_tr, y_tr)
                pred = model.predict(X_te)
                r = {"config": i, **cfg,
                     "accuracy": round(float(accuracy_score(y_te, pred)), 4),
                     "weighted_f1": round(float(f1_score(y_te, pred, average="weighted")), 4),
                     "macro_f1": round(float(f1_score(y_te, pred, average="macro")), 4),
                     "train_seconds": round(time.time() - t0, 1)}
                mlflow.log_params({"hidden_layers": str(cfg["hidden_layers"]), "activation": cfg["activation"],
                                   "max_iter": cfg["max_iter"]})
                mlflow.log_metrics({k: r[k] for k in ("accuracy", "weighted_f1", "macro_f1", "train_seconds")})
                results.append(r)
                print(f"cfg {i}: {cfg} -> acc={r['accuracy']} wF1={r['weighted_f1']} macroF1={r['macro_f1']}"
                      f" ({r['train_seconds']}s)")
        best = max(results, key=lambda r: r["weighted_f1"])
        mlflow.log_metrics({"best_weighted_f1": best["weighted_f1"], "best_config": best["config"]})
        summary = {"parent_run_id": parent.info.run_id, "selection_metric": "weighted_f1",
                   "best": best, "results": results}
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "tuning.json").write_text(json.dumps(summary, indent=2))
    print("BEST:", json.dumps(best))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Model registry: register the latest trained run as a 'challenger' and optionally
promote it to 'champion' if it beats the current champion.

Run:
  python -m src.models.register                 # register + compare + promote if better
  python -m src.models.register --no-promote    # register only
Writes reports/promotion.json. Needs MLFLOW_TRACKING_URI (DagsHub) for a shared registry.
"""
import argparse
import json
import sys

from mlflow.tracking import MlflowClient

from src.config import MODEL_DIR, REPORTS_DIR
from src.models.train import MODEL_NAME

PRIMARY_METRIC = "ann_weighted_f1"
MIN_IMPROVEMENT = 0.0     # challenger must be >= champion on the primary metric


def ensure_model(client: MlflowClient):
    try:
        client.get_registered_model(MODEL_NAME)
    except Exception:
        client.create_registered_model(MODEL_NAME, description="Diabetic patient clustering + ANN risk + recommendations")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-promote", action="store_true")
    args = ap.parse_args()
    art = json.loads((MODEL_DIR / "artifacts.json").read_text())
    run_id, metrics = art["mlflow_run_id"], art["metrics"]
    client = MlflowClient()
    ensure_model(client)
    run = client.get_run(run_id)
    mv = client.create_model_version(MODEL_NAME, source=f"{run.info.artifact_uri}/model", run_id=run_id,
                                     tags={"git_commit": art.get("git_commit", ""),
                                           "model_version": art["model_version"]})
    client.set_registered_model_alias(MODEL_NAME, "challenger", mv.version)
    decision = {"model": MODEL_NAME, "challenger_version": mv.version, "challenger_run": run_id,
                "metric": PRIMARY_METRIC, "challenger_value": metrics[PRIMARY_METRIC]}
    try:
        champ = client.get_model_version_by_alias(MODEL_NAME, "champion")
        champ_val = client.get_run(champ.run_id).data.metrics.get(PRIMARY_METRIC, float("-inf"))
        decision.update(champion_version=champ.version, champion_value=champ_val)
    except Exception:
        champ_val = float("-inf")
        decision.update(champion_version=None, champion_value=None)
    better = metrics[PRIMARY_METRIC] >= champ_val + MIN_IMPROVEMENT
    decision["promote"] = bool(better and not args.no_promote)
    if decision["promote"]:
        client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
        client.set_model_version_tag(MODEL_NAME, mv.version, "status", "champion")
    else:
        client.set_model_version_tag(MODEL_NAME, mv.version, "status", "rejected" if not better else "staged")
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "promotion.json").write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision, indent=2))
    print("PROMOTED to champion" if decision["promote"] else "NOT promoted - current champion kept")
    return 0


if __name__ == "__main__":
    sys.exit(main())

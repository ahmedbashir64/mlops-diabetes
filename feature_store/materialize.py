"""Feature store workflow (Feast):

  1. export engineered features (+ encounter_id entity key, event_timestamp) as the offline source
  2. feast apply (register entities / feature views)
  3. historical (offline) retrieval for training -> point-in-time correct
  4. materialize offline -> online (SQLite)
  5. online retrieval for low-latency inference + training/serving skew check

Run from repo root:  python feature_store/materialize.py
(uses its own environment: pip install -r feature_store/requirements.txt)
"""
import json
import subprocess  # nosec B404
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "feature_store" / "feature_repo"
sys.path.insert(0, str(ROOT))
from src.features.preprocessing import ANN_FEATURES, CLUSTERING_FEATURES  # noqa: E402

FEATURES = list(dict.fromkeys(CLUSTERING_FEATURES + ANN_FEATURES))
CLUSTER_VIEW = ["clustering_features:" + f for f in CLUSTERING_FEATURES]
RISK_VIEW = ["risk_interaction_features:" + f for f in ANN_FEATURES if f not in CLUSTERING_FEATURES]


def export_source() -> pd.DataFrame:
    df = pd.read_parquet(ROOT / "data/processed/features.parquet")
    out = df[["encounter_id"] + FEATURES].copy()
    # Synthetic but deterministic event times (dataset has no timestamps): spread over 1999-2008
    start = datetime(1999, 1, 1, tzinfo=UTC)
    days = (out["encounter_id"].rank(method="first") / len(out) * 3650).astype(int)
    out["event_timestamp"] = [start + timedelta(days=int(d)) for d in days]
    for c in ["time_in_hospital", "num_procedures", "num_medications", "number_diagnoses",
              "number_emergency", "number_inpatient", "number_outpatient",
              "medication_complexity", "gender_numeric"]:
        out[c] = out[c].astype("int64")
    for c in set(FEATURES) - {"time_in_hospital", "num_procedures", "num_medications", "number_diagnoses",
                              "number_emergency", "number_inpatient", "number_outpatient",
                              "medication_complexity", "gender_numeric"}:
        out[c] = out[c].astype("float64")
    (REPO / "data").mkdir(exist_ok=True)
    out.to_parquet(REPO / "data" / "encounter_features.parquet", index=False)
    return out


def validate(df: pd.DataFrame) -> dict:
    checks = {
        "entity_key_unique": bool(df["encounter_id"].is_unique),
        "no_null_features": bool(df[FEATURES].notna().all().all()),
        "non_negative_counts": bool((df[["number_inpatient", "number_emergency", "number_outpatient"]] >= 0).all().all()),
        "timestamps_present": bool(df["event_timestamp"].notna().all()),
    }
    checks["passed"] = all(checks.values())
    return checks


def main() -> int:
    from feast import FeatureStore
    src = export_source()
    quality = validate(src)
    print("Feature quality:", quality)
    if not quality["passed"]:
        return 1
    subprocess.run(["feast", "apply"], cwd=REPO, check=True)  # nosec B603 B607
    store = FeatureStore(repo_path=str(REPO))

    # offline / historical retrieval (training path)
    sample = src.sample(1000, random_state=42)
    entity_df = sample[["encounter_id", "event_timestamp"]]
    hist = store.get_historical_features(entity_df=entity_df, features=CLUSTER_VIEW + RISK_VIEW).to_df()
    print(f"Offline retrieval: {hist.shape[0]} rows x {hist.shape[1]} cols")

    # offline -> online
    store.materialize(start_date=datetime(1998, 12, 1, tzinfo=UTC),
                      end_date=datetime.now(UTC))

    # online retrieval (serving path)
    ids = sample["encounter_id"].head(5).tolist()
    online = store.get_online_features(features=CLUSTER_VIEW + RISK_VIEW,
                                       entity_rows=[{"encounter_id": i} for i in ids]).to_df()
    print("Online retrieval:\n", online[["encounter_id", "severity_score", "utilization_score",
                                         "age_severity_interaction"]].to_string(index=False))

    # training/serving skew: online values must equal the offline source values
    ref = src.set_index("encounter_id").loc[ids, FEATURES].reset_index(drop=True)
    skew = float(np.abs(online[FEATURES].to_numpy(float) - ref.to_numpy(float)).max())
    report = {"quality": quality, "offline_rows": int(hist.shape[0]), "online_rows": len(online),
              "max_train_serve_skew": skew, "skew_ok": skew < 1e-9}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "feature_store.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["skew_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""Input data drift detection: reference (training) data vs current (new) data.

Uses Evidently when installed (also writes an HTML report); otherwise falls back to
per-feature Kolmogorov-Smirnov tests + PSI so the check also runs inside Airflow.

Run:
  python -m src.monitoring.drift                       # reference vs itself (no drift)
  python -m src.monitoring.drift --simulate            # controlled drift scenario
  python -m src.monitoring.drift --current new.parquet
Exit code 2 when drift is detected (Airflow branches on reports/drift.json instead).
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

from src.config import REPORTS_DIR, ROOT, load_params
from src.features.preprocessing import ANN_FEATURES, CLUSTERING_FEATURES

FEATURES = sorted(set(ANN_FEATURES) | set(CLUSTERING_FEATURES))
DRIFT_SHARE_THRESHOLD = 0.3     # dataset drifted if >30% of features drift
P_VALUE = 0.05
PSI_THRESHOLD = 0.2


def simulate_drift(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Controlled scenario: older, sicker, more-hospitalised patient intake."""
    from src.features.preprocessing import AGE_MAP, engineer
    rng = np.random.default_rng(seed)
    out = df.sample(n=min(20000, len(df)), random_state=seed).copy()
    out["number_inpatient"] = out["number_inpatient"] + rng.poisson(2, len(out))
    out["number_emergency"] = out["number_emergency"] + rng.poisson(1, len(out))
    out["time_in_hospital"] = (out["time_in_hospital"] * 1.5).clip(upper=14).round()
    brackets = list(AGE_MAP)
    out["age"] = out["age"].map(lambda a: brackets[min(brackets.index(a) + 1, len(brackets) - 1)]
                                if a in brackets else a)
    return engineer(out)          # recompute all engineered features from shifted raw inputs


def _psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-6
    c = np.histogram(np.clip(cur, edges[0], edges[-1]), edges)[0] / len(cur) + 1e-6
    return float(np.sum((c - r) * np.log(c / r)))


def statistical_drift(ref: pd.DataFrame, cur: pd.DataFrame) -> dict:
    from scipy.stats import ks_2samp
    per_feature = {}
    for f in FEATURES:
        p = float(ks_2samp(ref[f], cur[f]).pvalue)
        psi = _psi(ref[f].to_numpy(float), cur[f].to_numpy(float))
        per_feature[f] = {"ks_p_value": round(p, 5), "psi": round(psi, 4),
                          "drifted": bool(p < P_VALUE and psi > PSI_THRESHOLD)}
    share = sum(v["drifted"] for v in per_feature.values()) / len(FEATURES)
    return {"method": "ks+psi", "drift_share": round(share, 3), "features": per_feature}


def evidently_drift(ref: pd.DataFrame, cur: pd.DataFrame, html_path) -> dict | None:
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except Exception:
        return None
    report = Report(metrics=[DataDriftPreset(drift_share=DRIFT_SHARE_THRESHOLD)])
    report.run(reference_data=ref[FEATURES], current_data=cur[FEATURES])
    report.save_html(str(html_path))
    res = report.as_dict()["metrics"][0]["result"]
    return {"method": "evidently", "drift_share": round(res["share_of_drifted_columns"], 3),
            "n_drifted": res["number_of_drifted_columns"], "html_report": str(html_path)}


def detect(ref: pd.DataFrame, cur: pd.DataFrame) -> dict:
    REPORTS_DIR.mkdir(exist_ok=True)
    result = evidently_drift(ref, cur, REPORTS_DIR / "drift_report.html") or statistical_drift(ref, cur)
    result["threshold"] = DRIFT_SHARE_THRESHOLD
    result["drift_detected"] = result["drift_share"] > DRIFT_SHARE_THRESHOLD
    result["n_reference"], result["n_current"] = len(ref), len(cur)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", help="parquet/csv of new engineered features")
    ap.add_argument("--simulate", action="store_true", help="use a simulated drifted batch")
    args = ap.parse_args()
    ref = pd.read_parquet(ROOT / load_params()["data"]["processed_path"])
    if args.simulate:
        cur = simulate_drift(ref)
    elif args.current:
        cur = pd.read_parquet(args.current) if args.current.endswith(".parquet") else pd.read_csv(args.current)
    else:
        cur = ref.sample(n=min(20000, len(ref)), random_state=1)
    result = detect(ref, cur)
    (REPORTS_DIR / "drift.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "features"}, indent=2))
    return 2 if result["drift_detected"] else 0


if __name__ == "__main__":
    sys.exit(main())

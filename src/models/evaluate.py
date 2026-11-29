"""Quality gates. Exit code 1 if any blocking gate fails -> CI stops, no deployment.

Run:  python -m src.models.evaluate   -> reports/metrics.json, reports/gates.json
"""
import json
import sys

from src.config import MODEL_DIR, REPORTS_DIR, load_params

GATE_TO_METRIC = {
    "min_ann_accuracy": "ann_accuracy",
    "min_ann_weighted_f1": "ann_weighted_f1",
    "min_silhouette": "silhouette",
    "min_spark_agreement": "spark_agreement",
    "min_cluster_share_pct": "min_cluster_share_pct",
}


def check_gates(metrics: dict, gates: dict) -> dict:
    results = {"blocking": [], "warning": []}
    for level in ("blocking", "warning"):
        for gate, threshold in gates.get(level, {}).items():
            metric = GATE_TO_METRIC[gate]
            value = metrics.get(metric)
            if value is None:          # e.g. spark_agreement when sklearn clustering was used
                results[level].append({"gate": gate, "status": "skipped"})
                continue
            results[level].append({"gate": gate, "metric": metric, "value": value, "threshold": threshold,
                                   "status": "pass" if value >= threshold else "fail"})
    results["passed"] = all(r["status"] != "fail" for r in results["blocking"])
    return results


def main() -> int:
    artifacts = json.loads((MODEL_DIR / "artifacts.json").read_text())
    metrics = artifacts["metrics"]
    results = check_gates(metrics, load_params()["gates"])
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (REPORTS_DIR / "gates.json").write_text(json.dumps(results, indent=2))
    for level in ("blocking", "warning"):
        for r in results[level]:
            print(f"[{level:8}] {r['status'].upper():7} {r['gate']}"
                  + (f": {r['value']} vs {r['threshold']}" if "value" in r else ""))
    print("QUALITY GATES PASSED" if results["passed"] else "QUALITY GATES FAILED - deployment blocked")
    return 0 if results["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

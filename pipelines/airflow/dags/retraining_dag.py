"""Retraining workflow: drift check -> (if drift or scheduled) revalidate + retrain ->
evaluate candidate -> compare with champion -> promote or keep current model.

Triggers:
  * schedule (weekly)                              -> retrain regardless of drift
  * manual run with conf {"simulate_drift": true}  -> controlled drift scenario for the demo
  * drift share > threshold (Evidently / KS+PSI)    -> retrain
"""
import json
import os
import subprocess  # nosec B404
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator

PROJECT = Path(os.getenv("PROJECT_DIR", "/opt/airflow/project"))

default_args = {"owner": "mlops-team", "retries": 1, "retry_delay": timedelta(minutes=1)}


def sh(*args, ok=(0,)):
    env = dict(os.environ)
    # Container-local MLflow store when no shared server is configured: the project's ./mlruns
    # was created on the host and stores host-absolute artifact paths that don't exist in here.
    env["MLFLOW_TRACKING_URI"] = env.get("MLFLOW_TRACKING_URI") or "file:///tmp/airflow-mlruns"
    res = subprocess.run(["python", "-m", *args], cwd=PROJECT, capture_output=True, text=True,  # nosec B603 B607
                         env=env)
    print(res.stdout[-4000:], res.stderr[-2000:])
    if res.returncode not in ok:
        raise RuntimeError(f"{args} exited {res.returncode}")
    return res.returncode


def check_drift(**context):
    conf = (context["dag_run"].conf or {})
    args = ["src.monitoring.drift"] + (["--simulate"] if conf.get("simulate_drift") else [])
    sh(*args, ok=(0, 2))                       # exit 2 = drift detected, not a failure
    result = json.loads((PROJECT / "reports/drift.json").read_text())
    print(f"drift_share={result['drift_share']} threshold={result['threshold']} method={result['method']}")
    return result


def decide(**context):
    drift = context["ti"].xcom_pull(task_ids="check_input_drift")
    scheduled = context["dag_run"].run_type == "scheduled"
    if drift["drift_detected"] or scheduled or (context["dag_run"].conf or {}).get("force"):
        return "revalidate_data"
    return "no_retraining_needed"


def retrain(**_):
    sh("src.features.preprocessing")
    sh("src.models.train")


def evaluate_candidate(**_):
    code = sh("src.models.evaluate", ok=(0, 1))
    gates = json.loads((PROJECT / "reports/gates.json").read_text())
    return {"passed": code == 0, "gates": gates}


def gate_branch(**context):
    ev = context["ti"].xcom_pull(task_ids="evaluate_candidate")
    return "compare_and_promote" if ev["passed"] else "reject_candidate"


def compare_and_promote(**_):
    if not os.getenv("MLFLOW_TRACKING_URI"):
        print("MLFLOW_TRACKING_URI not set - registry comparison skipped (local demo).")
        return
    sh("src.models.register")
    print((PROJECT / "reports/promotion.json").read_text())


with DAG(
    dag_id="retraining_dag",
    description="Drift-triggered and scheduled retraining with champion/challenger promotion",
    start_date=datetime(2026, 11, 1),
    schedule="@weekly",
    catchup=False,
    default_args=default_args,
    tags=["mlops", "retraining", "drift"],
) as dag:
    drift = PythonOperator(task_id="check_input_drift", python_callable=check_drift)
    branch = BranchPythonOperator(task_id="drift_or_schedule_trigger", python_callable=decide)
    skip = EmptyOperator(task_id="no_retraining_needed")
    revalidate = PythonOperator(task_id="revalidate_data", python_callable=lambda: sh("src.data.validation"))
    train = PythonOperator(task_id="retrain_model", python_callable=retrain)
    evaluate = PythonOperator(task_id="evaluate_candidate", python_callable=evaluate_candidate)
    gate = BranchPythonOperator(task_id="quality_gate", python_callable=gate_branch)
    promote = PythonOperator(task_id="compare_and_promote", python_callable=compare_and_promote)
    rejected = EmptyOperator(task_id="reject_candidate")

    drift >> branch >> [revalidate, skip]
    revalidate >> train >> evaluate >> gate >> [promote, rejected]

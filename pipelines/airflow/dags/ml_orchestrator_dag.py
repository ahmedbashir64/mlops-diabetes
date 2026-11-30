"""Airflow orchestrator: scheduled ingestion + validation, then triggers the Kubeflow pipeline.

Dual orchestration:
  Airflow  -> scheduling, data ingestion (S3 or local), data-quality gate, KFP trigger, reporting
  Kubeflow -> the containerised ML graph (preprocess -> train -> evaluate -> register | reject)

The whole flow runs from one DAG trigger (scheduled daily, or manually from the UI).
"""
import json
import os
import subprocess  # nosec B404
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator, ShortCircuitOperator
from airflow.sensors.python import PythonSensor

PROJECT = Path(os.getenv("PROJECT_DIR", "/opt/airflow/project"))
KFP_HOST = os.getenv("KFP_HOST", "http://host.docker.internal:8082")  # ml-pipeline-ui port-forward
S3_URI = os.getenv("RAW_DATA_S3_URI", "")            # e.g. s3://diabetes-mlops-artifacts-.../raw/diabetic_data.csv
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "")
RAW = PROJECT / "data/raw/diabetic_data.csv"

default_args = {
    "owner": "mlops-team",
    "retries": 2,
    "retry_delay": timedelta(minutes=1),
    "execution_timeout": timedelta(minutes=45),
}


def run(cmd: list[str]) -> str:
    res = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True)  # nosec B603
    print(res.stdout[-4000:], res.stderr[-2000:])
    if res.returncode not in (0,):
        raise RuntimeError(f"{' '.join(cmd)} exited {res.returncode}")
    return res.stdout


def fetch_raw_data(**_):
    """Ingest from S3 when configured; otherwise use the DVC-pulled local copy."""
    if S3_URI:
        import boto3
        bucket, key = S3_URI.removeprefix("s3://").split("/", 1)
        RAW.parent.mkdir(parents=True, exist_ok=True)
        boto3.client("s3").download_file(bucket, key, str(RAW))
        print(f"Downloaded {S3_URI} -> {RAW}")
    if not RAW.exists():
        raise FileNotFoundError(f"{RAW} missing - run `dvc pull` or set RAW_DATA_S3_URI")
    print(f"Raw data ready: {RAW} ({RAW.stat().st_size / 1e6:.1f} MB)")


def validate_data(**_) -> bool:
    """Data-quality gate. Returning False short-circuits the DAG (KFP is never triggered)."""
    res = subprocess.run(["python", "-m", "src.data.validation"], cwd=PROJECT,  # nosec B603 B607
                         capture_output=True, text=True)
    print(res.stdout[-3000:])
    report = json.loads((PROJECT / "reports/data_validation.json").read_text())
    if not report["passed"]:
        print("DATA VALIDATION FAILED - ML pipeline will not run:", report["errors"])
    return report["passed"]


def trigger_kubeflow(**context):
    """Submit the KFP run and return immediately (the sensor below waits for it)."""
    import kfp
    run = kfp.Client(host=KFP_HOST).create_run_from_pipeline_package(
        str(PROJECT / "pipelines/kubeflow/compiled_pipeline.yaml"),
        arguments={"mlflow_tracking_uri": MLFLOW_URI, "model_version": f"airflow-{context['ds_nodash']}"},
        run_name=f"airflow-{context['run_id']}",
        experiment_name="diabetes-recommendation",
        enable_caching=False,
    )
    print(f"KFP run submitted: {run.run_id}  UI: http://localhost:8082/#/runs/details/{run.run_id}")
    return run.run_id


def kubeflow_run_finished(ti, **_) -> bool:
    """Reschedule-mode sensor: frees the worker slot between checks (works with SequentialExecutor)."""
    import kfp
    from airflow.exceptions import AirflowFailException
    run_id = ti.xcom_pull(task_ids="trigger_kubeflow_pipeline")
    state = str(kfp.Client(host=KFP_HOST).get_run(run_id).state).upper()
    print(f"KFP run {run_id} state: {state}")
    if state in ("FAILED", "ERROR", "CANCELED", "CANCELING", "SKIPPED"):
        raise AirflowFailException(f"Kubeflow run {run_id} ended in state {state}")
    return state in ("SUCCEEDED", "SUCCESS")


def report(**context):
    run_id = context["ti"].xcom_pull(task_ids="trigger_kubeflow_pipeline")
    print(f"Pipeline complete. KFP run {run_id}. Candidate evaluated; promotion decided by gates + registry.")


with DAG(
    dag_id="ml_orchestrator_dag",
    description="Ingest -> validate -> trigger Kubeflow training pipeline",
    start_date=datetime(2026, 11, 1),
    schedule="@daily",
    catchup=False,
    default_args=default_args,
    tags=["mlops", "kubeflow", "diabetes"],
) as dag:
    fetch = PythonOperator(task_id="fetch_raw_data", python_callable=fetch_raw_data)
    validate = ShortCircuitOperator(task_id="validate_data_quality", python_callable=validate_data)
    trigger = PythonOperator(task_id="trigger_kubeflow_pipeline", python_callable=trigger_kubeflow)
    wait = PythonSensor(task_id="wait_for_kubeflow_run", python_callable=kubeflow_run_finished,
                        mode="reschedule", poke_interval=30, timeout=3600, retries=0)
    done = PythonOperator(task_id="report_results", python_callable=report)
    fetch >> validate >> trigger >> wait >> done

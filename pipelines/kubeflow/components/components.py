"""Kubeflow Pipelines (KFP v2) container components - parameter-passing design.

Steps exchange only small JSON parameters (row counts, metrics); model artifacts are
persisted to MLflow (the model registry / artifact store), not to KFP's MLMD artifact
lineage. This avoids KFP 2.4's driver crash in resolveUpstreamArtifacts seen on this
cluster, and mirrors a common production pattern (MLflow as the single artifact store).
Every step runs the same modular src/ code as DVC and CI, in the diabetes-ml image.
"""
from kfp import dsl
from kfp.dsl import OutputPath

IMAGE = "diabetes-ml:local"


@dsl.container_component
def validate_and_preprocess(n_rows: OutputPath(str)):
    """Step A: Pandera schema/quality validation + feature engineering."""
    return dsl.ContainerSpec(
        image=IMAGE, command=["sh", "-c"],
        args=['set -e; python -m src.data.validation; python -m src.features.preprocessing; '
              'mkdir -p "$(dirname "$0")"; '
              'python -c "import pandas as p;print(len(p.read_parquet(\'data/processed/features.parquet\')),end=\'\')" > "$0"',
              n_rows],
    )


@dsl.container_component
def train(upstream_rows: str, mlflow_tracking_uri: str, model_version: str, metrics_json: OutputPath(str)):
    """Step B: feature engineering + clustering + ANN training; model bundle logged to MLflow."""
    return dsl.ContainerSpec(
        image=IMAGE, command=["sh", "-c"],
        args=['set -e; echo "validated rows from step A: $0"; python -m src.features.preprocessing; '
              'export MLFLOW_TRACKING_URI="$1" MODEL_VERSION="$2"; '
              '[ -n "$MLFLOW_TRACKING_URI" ] || export MLFLOW_TRACKING_URI=file:///tmp/mlruns; '
              'python -m src.models.train; mkdir -p "$(dirname "$3")"; '
              'python -c "import json;a=json.load(open(\'models/artifacts.json\'));'
              'print(json.dumps({\'metrics\':a[\'metrics\'],\'model_version\':a[\'model_version\'],'
              '\'mlflow_run_id\':a[\'mlflow_run_id\']}),end=\'\')" > "$3"',
              upstream_rows, mlflow_tracking_uri, model_version, metrics_json],
    )


@dsl.container_component
def evaluate(metrics_json: str, gates_passed: OutputPath(str)):
    """Step C: quality gates on the candidate's metrics. Emits 'true'/'false' so the
    pipeline branches (conditional execution) instead of crashing."""
    return dsl.ContainerSpec(
        image=IMAGE, command=["sh", "-c"],
        args=['mkdir -p models "$(dirname "$1")"; printf "%s" "$0" > models/artifacts.json; '
              'if python -m src.models.evaluate; then printf true > "$1"; else printf false > "$1"; fi',
              metrics_json, gates_passed],
    )


@dsl.container_component
def register(metrics_json: str, mlflow_tracking_uri: str):
    """Step D (gates passed): register the MLflow run as 'challenger' and promote to
    'champion' only if it beats the current champion."""
    return dsl.ContainerSpec(
        image=IMAGE, command=["sh", "-c"],
        args=['set -e; echo "Candidate approved: $0"; export MLFLOW_TRACKING_URI="$1"; '
              'if [ -z "$MLFLOW_TRACKING_URI" ]; then '
              'echo "No shared MLflow URI (local demo) - registry step skipped, candidate APPROVED"; exit 0; fi; '
              'mkdir -p models; printf "%s" "$0" > models/artifacts.json; python -m src.models.register',
              metrics_json, mlflow_tracking_uri],
    )


@dsl.container_component
def reject(metrics_json: str):
    """Step D (gates failed): candidate logged but never registered or deployed."""
    return dsl.ContainerSpec(
        image=IMAGE, command=["sh", "-c"],
        args=['echo "QUALITY GATES FAILED - candidate rejected, nothing promoted: $0"', metrics_json],
    )

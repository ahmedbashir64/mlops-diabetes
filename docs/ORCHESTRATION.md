# Orchestration: Airflow + Kubeflow Pipelines, drift and retraining

## Roles (dual orchestration)
| Tool | Owns |
|---|---|
| **Airflow** (`docker-compose.airflow.yml`) | Scheduling, ingestion (S3 or DVC copy), data-quality gate, triggering Kubeflow, retraining workflow, drift checks |
| **Kubeflow Pipelines** (standalone 2.4 on kind) | The containerised ML graph: validate+preprocess → train → evaluate gates → register **or** reject |

One trigger of `ml_orchestrator_dag` runs everything end to end. Nobody runs notebook cells or scripts by hand.

## Kubeflow pipeline (`pipelines/kubeflow/`)
```
A. validate + feature engineering  (retries=2)  → features: Dataset
B. train (clustering + ANN)        (3G / 2 CPU) → model: Model  (+ MLflow run)
C. evaluate quality gates                       → metrics: Metrics, gates_passed: "true"/"false"
D. if gates_passed == "true"  → register challenger / promote if better than champion
   else                       → reject candidate (never registered, never deployed)
```
Each step runs the same `src/` modules as DVC and CI, inside the `diabetes-ml:local` image.
Outputs pass between steps as KFP artifacts (stored in MinIO).

## Run it
```bash
# 1. ML image for pipeline pods
docker build -f docker/Dockerfile.ml -t diabetes-ml:local .
kind load docker-image diabetes-ml:local --name mlops

# 2. compile the pipeline (also committed)
pip install kfp==2.9.0 && python pipelines/kubeflow/pipeline_definition.py

# 3. expose the KFP UI + API (keep this terminal open)
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8082:80 --address 0.0.0.0
#    KFP UI: http://localhost:8082

# 4. start Airflow
docker compose -f docker-compose.airflow.yml up --build -d
docker compose -f docker-compose.airflow.yml exec airflow cat /opt/airflow/standalone_admin_password.txt
#    Airflow UI: http://localhost:8081  (user: admin)
```
In Airflow, trigger **ml_orchestrator_dag**. It runs `fetch_raw_data → validate_data_quality → trigger_kubeflow_pipeline → report_results`,
and the run then appears in the KFP UI under the experiment *diabetes-recommendation*.

To record runs in the shared DagsHub registry, export these before `docker compose up`:
`MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`.

## Retraining and drift (`retraining_dag`)
```
check_input_drift → drift_or_schedule_trigger ─┬→ no_retraining_needed
                                               └→ revalidate_data → retrain_model → evaluate_candidate
                                                  → quality_gate ─┬→ compare_and_promote (champion/challenger)
                                                                   └→ reject_candidate
```
- **Triggers:** a weekly schedule, drift share above 0.3, or a manual run with conf `{"force": true}`.
- **Controlled drift demo:** Trigger DAG w/ config → `{"simulate_drift": true}`. This simulates older, more-hospitalised patients:
  about 56–62% of features drift, so the DAG branches to retrain.
- Drift detection uses **Evidently** (`pip install -r requirements-monitoring.txt`, which writes an HTML report to
  `reports/drift_report.html`) and falls back to KS-test + PSI when Evidently isn't installed.
- Promotion (`src/models/register.py`): the candidate becomes the MLflow alias `challenger`. It is promoted to `champion` only
  if its weighted F1 is at least the champion's; otherwise the champion is kept.

## Local drift check
```bash
python -m src.monitoring.drift              # same distribution → no drift (exit 0)
python -m src.monitoring.drift --simulate   # simulated intake shift → drift (exit 2)
```

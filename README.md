# Diabetic Patient Recommendation System — MLOps

An end-to-end MLOps system built on our Big Data course project (*"Diabetic Patient Recommendation System"*,
Sidra Saleem & Ahmed Akhtar Bashir). From hospital encounter data it:

1. **Clusters patients:** GMM k=3, selected from KMeans / Bisecting KMeans / GMM with k = 3–5.
2. **Predicts 30-day readmission risk:** an ANN with layers [9 → 20 → 16 → 12 → 3] outputs Low / Medium / High.
3. **Recommends medications per cluster:** `risk_adjusted = base_success × (1 − avg_risk/2 × 0.3)`.

**Dataset:** [UCI Diabetes 130-US Hospitals 1999–2008](https://archive.ics.uci.edu/dataset/296) (101,766 encounters, CC BY 4.0).

## Status
| Area | Status |
|---|---|
| Modular code (`src/data`, `features`, `models`, `serving`, `monitoring`) | ✅ |
| Pandera data validation, DVC pipeline (validate → preprocess → train → evaluate) | ✅ |
| MLflow tracking (params, metrics, artifacts, git commit, data hash) | ✅ (DagsHub URI to configure) |
| Quality gates (blocking + warning) | ✅ |
| pytest: 42 tests (unit, data, model, API, integration, regression, train/serve skew) | ✅ |
| Flask API + Prometheus `/metrics`, gunicorn Docker image | ✅ |
| Docker Compose: API + MLflow + Prometheus + Grafana (dashboard + alert rules) | ✅ |
| GitHub Actions: lint, Bandit, pip-audit, pipeline, tests, Trivy, ECR push, ECS deploy, rollback | ✅ (AWS to configure) |
| Kubernetes manifests (3 replicas, probes, HPA, kind config) | ✅ |
| AWS (ECR, ECS Fargate, S3, CloudWatch, IAM/OIDC) | ⏳ next |
| Airflow + Kubeflow, Feast, BentoML, Evidently drift + retraining | ⏳ next |

## Baseline (reproduces the original report)
| Metric | Report | This pipeline |
|---|---|---|
| GMM k=3 silhouette (Spark) | 0.7736 | 0.7844 |
| KMeans / BKM k=3 silhouette | 0.2608 / 0.1209 | 0.2608 / 0.1209 |
| ANN accuracy / weighted F1 | 56.53% / 0.5068 | 56.57% / 0.5072 |
| Large cluster: size, age, 30-day readmit | 97,394 · 66.1 · 10.93% | 97,370 · 66.1 · 10.92% |

## Repository layout
```
src/
  data/ingestion.py, validation.py      load raw CSV; Pandera schema + quality checks
  features/preprocessing.py             notebook feature engineering (shared by training AND serving)
  models/spark_clustering.py            optional: original PySpark clustering -> exports GMM params
  models/spark_gmm.py                   NumPy port of Spark GMM predict (100% agreement, no JVM)
  models/clustering.py, train.py        clustering + ANN + recommendations, logged to MLflow
  models/evaluate.py                    quality gates (exit 1 = deployment blocked)
  serving/app.py, model_loader.py       Flask API
  monitoring/metrics.py                 Prometheus metrics
tests/                                  pytest suite
configs/params.yaml                     all hyperparameters + gate thresholds (DVC params)
configs/env/{dev,prod}.env              environment-specific runtime config
dvc.yaml / dvc.lock                     reproducible pipeline definition + exact versions
docker/Dockerfile.api, docker-compose.yml
monitoring/prometheus, monitoring/grafana
k8s/                                    Deployment, Service, HPA, kind cluster config
aws/                                    ECS task definition, deployed-endpoint smoke test
.github/workflows/ci.yml, deploy.yml    CI/CD + manual rollback
reference/                              original Big Data notebook (source of truth for the port)
pipelines/, feature_store/              Airflow, Kubeflow, Feast (next phase)
```

## Quick start
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

dvc pull                     # data + Spark GMM export from the DagsHub remote
dvc repro                    # validate -> preprocess -> train -> evaluate (about 1 min)
pytest                       # 42 tests
mlflow ui                    # local runs (or open the DagsHub MLflow UI)

docker compose up --build -d # API :8080 · MLflow :5000 · Prometheus :9090 · Grafana :3000 (admin/admin)
```
Re-running the original Spark clustering is optional and needs Java:
`pip install -r requirements-spark.txt && python -m src.models.spark_clustering && dvc repro`.

## One-time setup: DagsHub (DVC remote + MLflow)
1. Create a DagsHub repo connected to the GitHub repo, then create a token under User Settings → Tokens.
2. Configure DVC and push the data:
```bash
dvc remote add -d origin https://dagshub.com/<USER>/<REPO>.dvc
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <USER>
dvc remote modify origin --local password <TOKEN>
dvc push
```
3. Configure MLflow by exporting these (and adding them to GitHub as described below):
```bash
export MLFLOW_TRACKING_URI=https://dagshub.com/<USER>/<REPO>.mlflow
export MLFLOW_TRACKING_USERNAME=<USER> MLFLOW_TRACKING_PASSWORD=<TOKEN>
```
4. GitHub → Settings → Secrets and variables → Actions:
   - **Secrets:** `DAGSHUB_USER`, `DAGSHUB_TOKEN`, `AWS_ROLE_ARN`
   - **Variables:** `MLFLOW_TRACKING_URI`, `AWS_REGION`, `ECR_REPOSITORY`, `ECS_CLUSTER`, `ECS_SERVICE`
   - **Environment `production`:** add yourselves as *Required reviewers*. This is the manual approval gate before deployment.

The AWS jobs are skipped until `AWS_REGION` is set, so CI works before AWS is ready.

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness/readiness |
| GET | `/model-info` | version, MLflow run id, git commit, metrics |
| GET | `/api/v1/clusters` | cluster profiles |
| GET | `/api/v1/analyze?cluster_id=0` | top medications for a cluster |
| POST | `/api/v1/predict` (alias `/predict`) | patient → cluster, risk, recommendations |
| GET | `/metrics` | Prometheus metrics |

Status codes: 400 for a malformed request, 404 for an unknown cluster, 413 when the batch has more than 100 patients, 422 for invalid fields.
Patient fields are never logged.

```bash
curl -X POST localhost:8080/api/v1/predict -H 'Content-Type: application/json' -d @sample_request.json
```

## Quality gates (`configs/params.yaml`)
| Gate | Threshold | Type |
|---|---|---|
| ANN accuracy | ≥ 0.53 | blocking |
| ANN weighted F1 | ≥ 0.48 | blocking |
| Clustering silhouette | ≥ 0.50 | blocking |
| sklearn ↔ Spark cluster agreement | ≥ 99.9% | blocking |
| Smallest cluster share | ≥ 1% | warning (currently 0.72%, a known limitation) |

To demonstrate a blocked deployment, open a PR that sets `max_iter: 5` under `ann` in `params.yaml`.
Accuracy drops, `evaluate` exits 1, and CI blocks the build and deployment.

## Kubernetes (kind)
```bash
kind create cluster --name mlops --config k8s/kind-config.yaml
docker build -f docker/Dockerfile.api -t diabetes-recommendation-api:local .
kind load docker-image diabetes-recommendation-api:local --name mlops
kubectl apply -f k8s/api-deployment.yaml -f k8s/api-service.yaml
curl localhost:30080/health
kubectl scale deployment diabetes-api --replicas=5
kubectl delete pod -l app=diabetes-api --wait=false | head -1   # self-healing demo
kubectl rollout undo deployment/diabetes-api                     # rollback
```

## Known limitations (for the report)
- The high GMM silhouette mostly reflects two tiny outlier clusters separated from one cluster holding 98% of patients.
- ANN accuracy is modest (56.6%, 3 classes) and almost never predicts High risk (0.3%).
- `race` is excluded from all model features. Fairness is still to be analysed across gender and age groups.

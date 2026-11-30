# MLOps Course Project — Final Technical Report
## Diabetic Patient Recommendation System: an end-to-end MLOps platform

**Course:** MLOps (MS Data Science, FAST-NUCES Lahore)  
**Author:** Ahmed Akhtar Bashir (25L-8029)  
**Repository:** https://github.com/ahmedbashir64/mlops-diabetes · **DagsHub (DVC + MLflow):** https://dagshub.com/ahmedbashir60/mlops-diabetes  
**Date:** 30 November 2026

> Screenshots referenced as `[E: <file>]` are in `docs/evidence/`. Section 13 maps every rubric item to its evidence.

---

## 1. Problem definition and objective

Hospitals readmit about 11% of diabetic patients within 30 days, and each readmission is costly and often avoidable. Our Big Data
course project built a three-stage analytics system on the **UCI Diabetes 130-US Hospitals (1999–2008)** dataset
(101,766 encounters, 50 attributes, CC BY 4.0):

1. **Patient segmentation:** clustering patients by clinical utilisation (Gaussian Mixture, k = 3).
2. **Readmission-risk prediction:** a feed-forward ANN that classifies each encounter as Low / Medium / High risk
   (not readmitted / readmitted after 30 days / readmitted within 30 days).
3. **Medication recommendation:** for each cluster, a ranking of diabetes medications by a risk-adjusted success score:
   `risk_adjusted = base_success_rate × (1 − (avg_ann_risk / 2) × 0.3)`.

The original system was a Colab notebook and a Flask API on GCP Cloud Run. When this project started, that API returned HTTP 503
because the GCP trial had ended. This project rebuilds it as a **reproducible, automated, tested, deployed and monitored ML
system** that meets the course specification.

## 2. Architecture

```mermaid
flowchart LR
  subgraph Dev["Developer + GitHub"]
    A[Push / PR] --> CI[GitHub Actions CI]
  end
  subgraph Data["Data & experiments"]
    DVC[(DVC remote<br/>DagsHub)] --- MLF[(MLflow<br/>DagsHub)]
    FEAST[(Feast<br/>offline parquet / online SQLite)]
  end
  subgraph CI_Pipeline["CI quality gates"]
    CI --> L[Ruff · Bandit · pip-audit]
    L --> P[dvc repro: validate → preprocess → train → evaluate gates]
    P --> T[pytest: 46 tests]
    T --> B[Docker build · smoke test · Trivy]
    B --> ECR[(Amazon ECR)]
  end
  ECR -->|manual approval<br/>environment: production| ECS[ECS Fargate<br/>Flask API]
  ECS --> CW[CloudWatch Logs]
  subgraph Orchestration["Local orchestration (kind)"]
    AF[Airflow<br/>ml_orchestrator_dag<br/>retraining_dag] -->|kfp client| KFP[Kubeflow Pipelines<br/>A → B → C → D/reject]
    K8S[K8s Deployment<br/>3 replicas + HPA]
  end
  subgraph Monitoring
    API2[API /metrics] --> PROM[Prometheus + 5 alert rules] --> GRAF[Grafana dashboard]
    DRIFT[Evidently / KS+PSI drift] --> AF
  end
  P -.-> MLF
  P -.-> DVC
```

**Automated steps:** CI on every push and PR, data validation, training, quality gates, tests, image build, scanning, ECR publish,
scheduled orchestration, drift checks and retraining.  
**Manual approval gates:** production deployment (a GitHub environment with a required reviewer), rollback (`deploy.yml`, run on
demand), and champion promotion (automatic only when the challenger is at least as good as the champion).

## 3. Repository and modular code

```
src/data/            ingestion.py, validation.py (Pandera schema + quality checks)
src/features/        preprocessing.py  ← shared by training, Flask, BentoML, Feast (no train/serve skew)
src/models/          spark_clustering.py (original PySpark), spark_gmm.py (NumPy port), clustering.py,
                     train.py (MLflow), tune.py, evaluate.py (gates), register.py (champion/challenger)
src/serving/         app.py (Flask), bentoml_service.py, model_loader.py
src/monitoring/      metrics.py (Prometheus), drift.py (Evidently / KS+PSI)
pipelines/airflow/   ml_orchestrator_dag.py, retraining_dag.py
pipelines/kubeflow/  components/, pipeline_definition.py, compiled_pipeline.yaml
feature_store/       feature_repo/ (entities, feature views, feature_store.yaml), materialize.py
configs/             params.yaml (hyperparameters + gate thresholds), env/{dev,prod}.env
docker/ k8s/ aws/ monitoring/ .github/workflows/ tests/
```

**Faithful port of the original model.** The notebook used PySpark ML. Running the original Spark clustering code reproduces the
report's KMeans and Bisecting-KMeans silhouettes to 4 decimals. The winning Spark GMM is exported, and `spark_gmm.py` reimplements
Spark's prediction in NumPy, including its pseudo-inverse for singular covariances. That port agrees with Spark on **100% of the
99,493 patients**, so serving needs no JVM.

| Metric | Original report | This system |
|---|---|---|
| Records after cleaning | 99,493 | 99,493 |
| KMeans k=3 / BKM k=3 silhouette | 0.2608 / 0.1209 | 0.2608 / 0.1209 |
| GMM k=3 silhouette (selected) | 0.7736 | 0.7844 |
| ANN accuracy / weighted F1 | 56.53% / 0.5068 | 56.57% / 0.5072 |
| Large cluster: age · severity · 30-day readmit | 66.1 · 8.78 · 10.93% | 66.1 · 8.78 · 10.92% |

`[E: 00a–00e legacy, 01_legacy_api_revived_in_docker]`

## 4. Git, DVC, DagsHub and reproducibility (9)

- **Git:** a meaningful commit history; the work went through branches → PRs → checks → merge (PR #1 CVE + GMM fix, PR #2 AWS,
  PR #3 infrastructure hardening, PR #4 orchestration, Feast, tuning and BentoML). `main` is protected by required status checks.
  `[E: 04j, 04k, 12a, 12b]`
- **DVC:** tracks the raw dataset and the Spark GMM export. `dvc.yaml` defines `validate → preprocess → train → evaluate`, with
  parameters coming from `configs/params.yaml`. The DagsHub remote and the local cache are in sync. `[E: 03a, 03c]`
- **Reproducibility:** the pipeline was reproduced on a second machine (a MacBook) and in CI with matching metrics. Every MLflow run
  is tagged with `git_commit`, `data_md5` and `raw_data_md5`. To recover an earlier version:
  `git checkout <sha> && dvc checkout && dvc repro`.
- **`.dvc` file handling (a real incident):** CI failed with "missing cache files". The cause was an earlier `dvc commit -f`, which
  re-hashed the data locally. The fix and the lesson: a `dvc push` and the commit of its updated `.dvc` pointers must always happen
  together. When two branches conflict on a `.dvc` file, keep the pointer whose hash exists on the remote (`dvc status -c`), then
  run `dvc checkout`. `[E: 04d]`

## 5. MLflow tracking, tuning and registry (9)

- Every `train` run logs params (ANN config, clustering mode), metrics (accuracy, weighted F1, a silhouette for each algorithm and k,
  Spark agreement, minimum cluster share, training time), artifacts (models, `artifacts.json`, the classification report) and tags
  (commit, data hashes). The tracking server is DagsHub. `[E: 03e_dagshub_mlflow_experiments]`
- **Tuning (`src/models/tune.py`):** 5 ANN configurations run as nested MLflow runs:

| Config | Layers | Activation | Accuracy | Weighted F1 | Macro F1 |
|---|---|---|---|---|---|
| 0 (baseline) | 20-16-12 | logistic | 0.5625 | 0.5066 | 0.3685 |
| 1 | 32-16 | logistic | 0.5631 | 0.5085 | 0.3710 |
| 2 | 64-32 | relu | 0.5633 | 0.5091 | 0.3729 |
| 3 | 16 | relu | **0.5675** | 0.5089 | 0.3669 |
| **4 (selected)** | 32-32-16 | tanh | 0.5628 | **0.5104** | **0.3740** |

  The selection metric is **weighted F1**, because the classes are imbalanced. Config 4 also has the best macro F1. The gain over
  the baseline is small (+0.004), which shows the model is limited by its features rather than its architecture.
- **Registry (`src/models/register.py`):** every candidate becomes the alias `challenger`. It is promoted to `champion` only if
  `weighted_f1(challenger) ≥ weighted_f1(champion)`; otherwise the champion is kept and the version is tagged `rejected`. The
  decision is written to `reports/promotion.json`.

## 6. Feature store — Feast (6)

| Item | Value |
|---|---|
| Entity | `encounter` (join key `encounter_id`, INT64) |
| Feature views | `clustering_features` (12), `risk_interaction_features` (4) |
| Source | engineered parquet with a deterministic `event_timestamp` (the dataset has no timestamps) |
| Stores (dev) | offline: file/parquet · online: SQLite |
| Production choice | offline: S3 + Athena/Redshift · online: DynamoDB or Redis |
| Owner / freshness | data-ml-engineering · TTL 10 years (historical data); a 1-day SLA in production |

`feature_store/materialize.py` does the following: quality checks (unique entity keys, no nulls, non-negative counts, timestamps
present) → `feast apply` → **offline historical retrieval** (1,000 rows, point-in-time correct) → **materialization** of 99,493 rows
into the online store → **online retrieval** → a **training/serving skew check** (max |online − offline| = **0.0**).
`[E: 11a_feast_offline_online_skew_ok]`

## 7. Automated pipelines — Airflow and Kubeflow (12)

**Airflow `ml_orchestrator_dag`** (daily, retries 2): `fetch_raw_data` (S3 if configured, otherwise the DVC copy) →
`validate_data_quality` (a ShortCircuitOperator: if the data fails, Kubeflow is never triggered) → `trigger_kubeflow_pipeline`
(submits through the KFP API with run parameters) → `wait_for_kubeflow_run` (a **reschedule-mode sensor**) → `report_results`.

**Kubeflow pipeline:** A *validate + feature engineering* (retries 2) → B *train* → C *evaluate quality gates* → `dsl.If` gates
passed → D *register challenger/promote*, `dsl.Else` → *reject candidate*. **Conditional execution** is a first-class part of the
graph. Each step runs the same `src/` modules in the `diabetes-ml` image.

**Evidence:** Airflow triggered Kubeflow with parameters (`model_version=airflow-20261128`) `[E: 10f, 10g]`. **Step A executed
successfully inside Kubeflow** `[E: 10u]`. Airflow's sensor **correctly detected the failure of a downstream Kubeflow run** and
skipped reporting `[E: 10y]`. The DAG graph is in `[E: 10n]`.

**Airflow retraining DAG ran end to end** (Section 12): drift check → branch to retraining (the no-retrain branch skipped) → revalidate →
retrain → evaluate → quality gate → compare_and_promote (the reject branch skipped). `[E: 12i, 12j, 12k]`

**Infrastructure incidents (each diagnosed from logs):**

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 1 | MinIO `ImagePullBackOff` | KFP 2.4 pins a `gcr.io` MinIO image that is no longer published; MinIO also withdrew its Docker Hub/Quay images in 2026 | Switched to `cgr.dev/chainguard/minio` |
| 2 | Pipeline pods `ImagePullBackOff` | `gcr.io/ml-pipeline/argoexec:v3.4.17-license-compliance` deleted | Pointed the executor at `quay.io/argoproj/argoexec:v3.4.17` (deployment + configmap) |
| 3 | Airflow scheduler froze | A blocking wait on Kubeflow held the only slot of the SequentialExecutor | Replaced it with a submit task plus a reschedule-mode sensor |
| 4 | `workflow-controller` CrashLoop | Argo 3.4 binds metrics port 9090 twice (`address already in use`) | Disabled controller metrics/telemetry in the configmap |
| 5 | Steps marked Error after success | Upstream argoexec needs `workflowtaskresults`, but KFP 2.4's RBAC doesn't grant it | Added a Role/RoleBinding for `pipeline-runner` |
| 6 | Step B driver panic in `resolveUpstreamArtifacts` | KFP's metadata store (MLMD) on this cluster never registered `system.Pipeline` types (`GetContextType failed`), so the outputs of upstream tasks can't be resolved | Rewrote the pipeline to pass only parameters, with models stored in MLflow. The panic persists because it affects all upstream resolution: **an open KFP 2.4 platform issue, documented as a limitation** |

**Limitation and production plan:** the Airflow and Kubeflow integration and single-step execution are demonstrated; the full
multi-step Kubeflow run is blocked by issue 6. In production we would use a supported, current KFP release on a managed cluster
(EKS or Vertex), or run the same `src/` stages as Airflow `KubernetesPodOperator` tasks. The same stages already run end to end
through `dvc repro` in CI on every push.

## 8. Testing and CI/CD (12)

**46 pytest tests:** unit (feature formulas match the notebook), data (schema, invalid ages, negative counts, unknown targets,
duplicate keys, row count), model (output shapes, probabilities sum to 1, gate logic, a regression floor against the report, the
recommendation formula, the singular-covariance GMM), API (valid, batch, missing fields, invalid values, non-JSON, the 413 batch
limit, 404/405, `/metrics`), integration (raw → models → prediction; API prediction equals the batch prediction), **skew** (batch
features equal API-payload features), and drift (no drift on the same distribution, drift on the simulated scenario).

**`ci.yml`:** Ruff → Bandit → **pip-audit** → `dvc pull` → `dvc repro` (data validation → training → **blocking quality gates**) →
pytest with coverage → Docker build → container smoke test → **Trivy** (fails on fixable CRITICAL) → ECR push (via OIDC) → ECS
deploy behind the **`production` environment approval** → deployed smoke test.

**Gates that blocked the pipeline for real reasons (no staged demos):**

1. **pip-audit** blocked the build on CVEs in `flask 3.0.3` and `pyarrow 18.1.0`. Fixed in PR #1 (flask 3.1.3, pyarrow 23.0.1,
   `mlflow-skinny`). `[E: 04b]`
2. **The quality gate** blocked deployment when the CI-trained clustering agreed with Spark on only **99.05%** (the threshold is 99.9%).
   Root cause: one GMM covariance eigenvalue sat at 0.999× Spark's rank tolerance, so different CPUs/LAPACK builds rounded it
   differently. Fixed with a tolerance margin and a regression test that proves the old rule was unstable. `[E: 04e, 04g]`
3. **Trivy** failed because the upstream action tag had been removed. Replaced with the pinned `aquasec/trivy:0.58.1` container. `[E: 04f]`

## 9. Containerisation and serving — Docker, Flask, BentoML (10)

- `docker/Dockerfile.api`: `python:3.12-slim`, pinned deps, **non-root user (uid 10001)**, healthcheck, gunicorn; contains code +
  the approved model bundle only, with no data and no secrets.
- `docker-compose.yml`: API + MLflow + Prometheus + Grafana. `configs/env/dev.env` and `prod.env` keep the environments separate.
  `[E: 02a, 02b]`
- **Flask API:** `/health`, `/model-info` (version, MLflow run id, git commit, metrics), `/predict` and `/api/v1/predict`, the legacy
  `/api/v1/clusters` and `/api/v1/analyze`, and `/metrics`. Input validation, status codes 400/404/405/413/422, and no patient fields
  in logs.
- **BentoML** (`src/serving/bentoml_service.py`, `bentofile.yaml`): the same bundle and feature code, Pydantic request schemas
  (invalid input returns 400), and versioned Bento builds via `bentoml build && bentoml containerize`.
- **Hugging Face:** not used. The problem is tabular, and a transformer model has no advantage on these 12 numeric features. The spec
  allows this for tabular problems.

## 10. AWS deployment (12)

`aws/setup_aws.sh` is idempotent and creates the following in **ap-south-1**:
- a **$10 monthly budget** with alerts at 50%, 80% and the 100% forecast (created first)
- **ECR** (scan on push, keeps the last 10 images)
- a **private, versioned, encrypted S3** bucket
- **CloudWatch** logs with 14-day retention
- the ECS task execution role
- the **GitHub OIDC provider and a least-privilege deploy role** (push to one repository, update one service, pass one role)
- an **ECS Fargate** cluster and service (0.25 vCPU / 0.5 GB, deployment circuit breaker with automatic rollback)
- a security group that allows **TCP 8080 only**

`teardown_aws.sh` scales the service to zero or deletes everything.

**Deployment and rollback (all through CI):**
1. v1 `f6fe3b4` was deployed after **manual approval**. `[E: 06j–06t]`
2. v2 `63f75e3` was deployed via PR #3. `[E: 07a–07g]`
3. **Rolled back to v1** with `deploy.yml` (redeploying an existing ECR image, no rebuild). `/model-info` confirmed `git_commit`
   `f6fe3b4` before and after. `[E: 07h–07m]`

A live prediction was served from AWS. `[E: 06u]` After PR #4 merged, CI run #12 paused at the `production` gate. The approval
was given from the GitHub mobile app, and the deployment then completed (20 m total). `[E: 12d, 12e]`

**OIDC incident:** CloudTrail showed that GitHub now issues ID-based subjects (`repo:owner@<id>/repo@<id>:ref:…`). The trust policy
was updated to accept them, which is more secure: a repository deleted and recreated under the same name can't assume the role.
`[E: 06h, 06i]`

## 11. Kubernetes (6)

kind cluster: Deployment (3 replicas, liveness and readiness probes on `/health`, resource requests and limits, non-root), a
NodePort Service, and an HPA (2–6 replicas at 70% CPU).

**Demonstrated:**
- 3 pods behind one Service (3 endpoints = load balancing)
- **self-healing**: a deleted pod was replaced immediately
- **scaling** 3 → 5 → 3
- a **rolling update and `rollout undo`**

**Limitations:** the NodePort is single-node, the HPA needs metrics-server, and the AWS production path is ECS rather than EKS, for
cost. `[E: 08a–08h]`

## 12. Monitoring, drift and retraining (6) · Security (2)

**Prometheus metrics:** request count and latency by endpoint and status, predictions by model version / cluster / risk class,
data-quality rejections by reason, a model-info gauge, and histograms of input feature values.
**Five alert rules:** HighErrorRate (>5% 5xx), HighLatencyP95 (>500 ms), DataQualityFailures, **HighRiskShareDrift** (High-risk
share >5% against a training baseline of about 0.3%), and ApiDown.
**Grafana dashboard:** provisioned as code. `[E: 05a–05c]`
**Alert demonstration:** the API container was stopped, and `ApiDown` went **Pending → Firing** after its 1-minute `for:` window. On
restart it **resolved** to inactive. `[E: 05d, 05e, 05f]`
**CloudWatch:** holds the ECS application logs.

**Drift and retraining (`retraining_dag`):** the drift check uses **Evidently** (HTML report) and falls back to KS-test + PSI. It
branches to retraining when **drift share > 30%**, on the weekly schedule, or with `force`. Then it revalidates → retrains →
evaluates the gates → runs a champion/challenger comparison → promotes or rejects. In the controlled drift scenario (older, more
hospitalised patients), **56–62% of features drifted** and retraining ran. On the same distribution, 0% drifted. In the Airflow run,
the retrained candidate scored accuracy 0.565, weighted F1 0.5071, silhouette 0.7844 and Spark agreement 1.0, passed the gates and
reached `compare_and_promote`. `[E: 12i–12k]` One incident is worth noting: the first retrain failed because the project's
`mlruns/` held host-absolute artifact paths. The fix gives the container its own MLflow store unless a shared tracking server is
configured. `[E: 12g]`
**Investigation runbook:** an alert → Grafana panels (which feature or class shifted) → `reports/drift.json` / the Evidently report
→ data-quality logs → trigger `retraining_dag` → the candidate is gated and compared → promotion, or rollback via `deploy.yml`.

**Security measures in place:**
- OIDC (no long-lived AWS keys)
- least-privilege IAM
- GitHub secrets for DagsHub
- a non-root container
- Bandit, pip-audit and Trivy in CI
- request validation, a batch-size limit and no patient data in logs
- 14-day log retention
- an S3 public-access block and encryption
- a security group limited to port 8080
- a budget alert

### Risk assessment

| Risk | Impact | Mitigation |
|---|---|---|
| **Bias from sensitive attributes** (race, gender, age) | Unequal risk scores or recommendations across groups | `race` is excluded from all features; gender and age are used only as clinical covariates; per-group metrics before promotion (planned) |
| **Patient data leakage** via logs or images | Privacy breach | No request bodies in logs; no data in images; 14-day retention; S3 encryption and public-access block |
| **A worse model promoted automatically** | Harmful recommendations | Blocking gates, champion/challenger comparison, a manual approval environment, one-click rollback |
| **Upstream dependency removal / supply chain** (seen 3 times: MinIO, argoexec, the Trivy action) | Broken builds or clusters | Pinned versions, image scanning, mirroring critical images to ECR |
| **Degenerate clusters** (98% of patients in one cluster; 0.72% smallest) | Recommendations dominated by a single segment | A cluster-share warning gate; report it to clinicians as a known limitation |

**Ethics and limitations:** the model is **decision support, not diagnosis**. The ANN reaches 56.6% accuracy on 3 classes and rarely
predicts High risk (0.3%), so it under-flags the riskiest patients and must not be used for triage. The medication "success rate"
is observational: it shows correlation, not a causal treatment effect. The data is from 1999–2008 US hospitals and may not
generalise to other populations.

## 13. Evidence index (rubric → screenshots in `docs/evidence/`)

| Rubric area | Evidence |
|---|---|
| Problem, dataset, modular code | 00a–00e, 01, README, `src/` |
| Git, DVC, DagsHub | 03a–03e, 04j–04k, 12a–12b |
| MLflow, tuning, registry | 03e, `reports/tuning.json`, DagsHub nested runs |
| Feast | 11a |
| Airflow and Kubeflow | 09a–09g, 10a–10z, 12i–12k |
| Testing and CI/CD | 04a–04i |
| Docker, Flask, BentoML | 02a–02b, BentoML smoke test |
| AWS | 06a–07m, 12d–12e |
| Kubernetes | 08a–08h |
| Monitoring and drift | 05a–05f (Pending → Firing → resolved), 12i–12k (retraining_dag) |

## 14. Reproduce

```bash
git clone https://github.com/ahmedbashir64/mlops-diabetes && cd mlops-diabetes
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements-dev.txt
dvc pull && dvc repro && pytest            # pipeline + 46 tests
docker compose up --build -d               # API :8080, MLflow :5000, Prometheus :9090, Grafana :3000
./aws/setup_aws.sh ap-south-1 <email>      # AWS (then add the printed GitHub secrets and variables)
```
See `README.md`, `docs/ORCHESTRATION.md` and `docs/FEATURE_STORE_AND_SERVING.md` for Airflow, Kubeflow, Feast and BentoML.
**Cleanup:** `./aws/teardown_aws.sh ap-south-1 --all`.

## 15. Individual contribution statement

This project was completed by **Ahmed Akhtar Bashir**. Recovering the legacy notebook and dataset, porting the PySpark model,
building the data and ML pipeline, CI/CD, Docker, AWS, Kubernetes, orchestration, the feature store, serving, monitoring and this
report were all done by the author. AI assistance (Claude) was used for code generation and debugging, and every component was run,
verified and evidenced by the author.

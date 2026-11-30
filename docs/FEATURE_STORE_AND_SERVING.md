# Feature store (Feast), tuning (MLflow) and BentoML serving

## Feast (`feature_store/`)
| Item | Value |
|---|---|
| Entity | `encounter` (join key `encounter_id`, INT64; stable key from the UCI dataset) |
| Feature views | `clustering_features` (12 GMM inputs), `risk_interaction_features` (4 ANN interaction features) |
| Source | `encounter_features.parquet`, exported from `data/processed/features.parquet` with an `event_timestamp` |
| Transformations | `src/features/preprocessing.py`, the same code used by training, the API and BentoML |
| Owner / freshness | data-ml-engineering · historical dataset (TTL 10 years); a production target would be a 1-day freshness SLA |
| Dev stores | offline: file (parquet) · online: SQLite |
| Production choice | offline: S3 + Athena/Redshift · online: DynamoDB or Redis (low-latency key lookups) |

```bash
python -m venv .venv-feast && source .venv-feast/bin/activate
pip install -r feature_store/requirements.txt pandas scikit-learn
python feature_store/materialize.py
```
This does five things: exports the source → `feast apply` → offline historical retrieval (1,000 rows) → materializes all 99,493 rows
into the online store → online retrieval for 5 encounters. Quality checks cover unique entity keys, no nulls, non-negative counts and
timestamps present. A **training/serving skew** check compares online values with the offline source; the max diff is 0.0.
Results are written to `reports/feature_store.json`.

## Hyperparameter tuning (`src/models/tune.py`)
Five ANN configurations run as nested MLflow runs under the parent run `ann-tuning`, each logging accuracy, weighted F1, macro F1 and
training time. The run uses a 30% stratified sample for speed, and results go to `reports/tuning.json`.

| Config | Hidden layers | Activation | Accuracy | Weighted F1 | Macro F1 |
|---|---|---|---|---|---|
| 0 (report baseline) | 20-16-12 | logistic | 0.5625 | 0.5066 | 0.3685 |
| 1 | 32-16 | logistic | 0.5631 | 0.5085 | 0.3710 |
| 2 | 64-32 | relu | 0.5633 | 0.5091 | 0.3729 |
| 3 | 16 | relu | **0.5675** | 0.5089 | 0.3669 |
| **4 (selected)** | 32-32-16 | tanh | 0.5628 | **0.5104** | **0.3740** |

Config 4 is selected on weighted F1, and it also has the best macro F1, which matters because the classes are imbalanced. The gain over
the baseline is small (+0.004 weighted F1). The model is limited by the features rather than the architecture, so feature work is the
next lever. The registry (`src/models/register.py`) promotes a challenger only if it is at least as good as the champion.

## BentoML (`src/serving/bentoml_service.py`)
Same model bundle and feature code as Flask, with Pydantic request validation (invalid input returns HTTP 400).
```bash
pip install -r requirements-bentoml.txt
bentoml serve src.serving.bentoml_service:DiabetesRecommender --port 3001
curl -X POST localhost:3001/health -H 'Content-Type: application/json' -d '{}'
curl -X POST localhost:3001/predict -H 'Content-Type: application/json' -d "{\"patients\":[$(cat sample_request.json)]}"
bentoml build -f bentofile.yaml && bentoml containerize diabetes_recommender:latest   # versioned serving artifact + image
```
Flask stays the required production API, deployed to ECS. BentoML is the alternative packaging path: a versioned Bento that includes
the model, code and dependencies, and can be promoted through the same CI flow (build → test → push to ECR).

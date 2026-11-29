"""Prometheus metrics exposed by the API at GET /metrics."""
from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("api_requests_total", "HTTP requests", ["method", "endpoint", "status"])
LATENCY = Histogram("api_request_latency_seconds", "Request latency", ["endpoint"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
PREDICTIONS = Counter("model_predictions_total", "Predictions served",
                      ["model_version", "cluster_id", "risk"])
DATA_QUALITY_FAILURES = Counter("data_quality_failures_total", "Rejected prediction inputs", ["reason"])
MODEL_INFO = Gauge("model_info", "Currently loaded model (value always 1)", ["model_version"])
# Input-drift signals: distribution of key engineered features seen in production
FEATURE_VALUE = Histogram("input_feature_value", "Engineered feature values at inference", ["feature"],
                          buckets=(0, 1, 2, 5, 10, 15, 20, 30, 50, 100))

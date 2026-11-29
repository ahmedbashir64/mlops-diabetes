"""Patient clustering: reuse the Spark-trained GMM (faithful to the report) or run a
scikit-learn search when no Spark export is available."""
import json

import numpy as np
from sklearn.cluster import BisectingKMeans, KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODEL_DIR
from src.features.preprocessing import CLUSTERING_FEATURES
from src.models.spark_gmm import SparkGaussianMixture

SEED = 42


def load_spark_clusters(df) -> tuple[Pipeline, dict]:
    p = np.load(MODEL_DIR / "spark_clusters.npz")
    info = json.loads((MODEL_DIR / "spark_clustering.json").read_text())
    scaler = StandardScaler(with_mean=False).fit(df[CLUSTERING_FEATURES])
    scaler.scale_ = p["scaler_std"]              # Spark StandardScaler(withMean=False)
    if info["best_algorithm"] == "GaussianMixture":
        model = SparkGaussianMixture(p["weights"], p["means"], p["covariances"])
    else:
        model = KMeans(n_clusters=info["k"], n_init=1).fit(p["centers"])
        model.cluster_centers_ = p["centers"]
    pipe = Pipeline([("scaler", scaler), ("model", model)])
    result = {"source": "spark_export", "best_algorithm": info["best_algorithm"], "k": info["k"],
              "silhouette": info["silhouette"], "comparison": info["comparison"]}
    if "predictions" in p.files and len(p["predictions"]) == len(df):
        result["spark_agreement"] = round(
            float((pipe.predict(df[CLUSTERING_FEATURES]) == p["predictions"]).mean()), 5)
    return pipe, result


def sklearn_cluster_search(df, algorithms, k_values, sample=20000) -> tuple[Pipeline, dict]:
    scaler = StandardScaler(with_mean=False).fit(df[CLUSTERING_FEATURES])
    X = scaler.transform(df[CLUSTERING_FEATURES])
    idx = np.random.RandomState(SEED).choice(len(X), size=min(sample, len(X)), replace=False)
    comparison, best = [], None
    for algo in algorithms:
        for k in k_values:
            model = {"KMeans": KMeans(n_clusters=k, random_state=SEED, max_iter=50, n_init=1),
                     "BisectingKMeans": BisectingKMeans(n_clusters=k, random_state=SEED, max_iter=50),
                     "GaussianMixture": GaussianMixture(n_components=k, random_state=SEED, max_iter=50),
                     }[algo].fit(X)
            sil = float(silhouette_score(X[idx], model.predict(X)[idx], metric="sqeuclidean"))
            comparison.append({"algorithm": algo, "k": k, "silhouette": round(sil, 4)})
            if best is None or sil > best[2]:
                best = (algo, k, sil, model)
    algo, k, sil, model = best
    return (Pipeline([("scaler", scaler), ("model", model)]),
            {"source": "sklearn_search", "best_algorithm": algo, "k": k,
             "silhouette": round(sil, 4), "comparison": comparison})

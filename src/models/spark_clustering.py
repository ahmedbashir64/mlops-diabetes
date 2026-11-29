"""Optional stage (PySpark, faithful to 'Final diabetic.ipynb' cells 3-5).

Runs the original Spark clustering comparison (KMeans / BisectingKMeans / GaussianMixture,
k = 3..5, Spark silhouette), then exports the winning model's parameters so serving does
NOT need Spark/Java:
  models/spark_clusters.npz   -> scaler std + GMM weights/means/covariances (or KMeans centers)
  models/spark_clustering.json -> comparison table + best model info

Run (needs Java + requirements-spark.txt):  python -m src.models.spark_clustering
Outputs are DVC-tracked, so normal pipeline runs reuse them without Spark.
"""
import json
import os

import numpy as np
from pyspark.ml.clustering import BisectingKMeans, GaussianMixture, KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lit, when

from src.config import MODEL_DIR, ROOT, load_params
from src.features.preprocessing import CLUSTERING_FEATURES, MED_COLUMNS

DATA = str(ROOT / load_params()["data"]["raw_path"])
OUT = str(MODEL_DIR)


def main():
    spark = (SparkSession.builder.appName("DiabetesAnalysis")
             .config("spark.driver.memory", "4g").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    df = spark.read.csv(DATA, header=True, inferSchema=True)
    drop = ['encounter_id', 'patient_nbr', 'weight', 'payer_code', 'medical_specialty',
            'admission_type_id', 'discharge_disposition_id', 'admission_source_id']
    df = df.drop(*drop)
    for c in df.columns:
        df = df.withColumn(c, when(col(c) == '?', None).otherwise(col(c)))
    df = df.na.drop(subset=['race', 'gender', 'age'])

    df = df.withColumn(
        'severity_score',
        col('time_in_hospital') * 0.4 + col('num_procedures') * 0.3 + col('num_medications') * 0.2 +
        col('number_emergency') * 3.0 + col('number_inpatient') * 2.0 + col('number_diagnoses') * 0.25
    ).withColumn(
        'age_numeric',
        when(col('age') == '[0-10)', 5).when(col('age') == '[10-20)', 15).when(col('age') == '[20-30)', 25)
        .when(col('age') == '[30-40)', 35).when(col('age') == '[40-50)', 45).when(col('age') == '[50-60)', 55)
        .when(col('age') == '[60-70)', 65).when(col('age') == '[70-80)', 75).when(col('age') == '[80-90)', 85)
        .otherwise(95)
    ).withColumn(
        'utilization_score', col('number_outpatient') * 0.5 + col('number_emergency') * 2.0 +
        col('number_inpatient') * 3.0
    ).withColumn('gender_numeric', when(col('gender') == 'Male', 1).otherwise(0))
    expr = lit(0)
    for m in MED_COLUMNS:
        expr = expr + when(col(m).isin(['Up', 'Down', 'Steady']), 1).otherwise(0)
    df = df.withColumn('medication_complexity', expr)
    print(f"Records after cleaning: {df.count():,}")

    assembled = VectorAssembler(inputCols=CLUSTERING_FEATURES, outputCol='features').transform(df)
    scaler_model = StandardScaler(inputCol='features', outputCol='scaled_features',
                                  withStd=True, withMean=False).fit(assembled)
    scaled = scaler_model.transform(assembled).cache()
    evaluator = ClusteringEvaluator(featuresCol='scaled_features', metricName='silhouette')

    results, best = [], None
    for algo in ['KMeans', 'BisectingKMeans', 'GaussianMixture']:
        for k in [3, 4, 5]:
            if algo == 'KMeans':
                est = KMeans(k=k, featuresCol='scaled_features', seed=42, maxIter=50)
            elif algo == 'BisectingKMeans':
                est = BisectingKMeans(k=k, featuresCol='scaled_features', seed=42, maxIter=50)
            else:
                est = GaussianMixture(k=k, featuresCol='scaled_features', seed=42, maxIter=50)
            model = est.fit(scaled)
            sil = evaluator.evaluate(model.transform(scaled))
            results.append({'algorithm': algo, 'k': k, 'silhouette': round(float(sil), 4)})
            print(f"  {algo} (k={k}): {sil:.6f}")
            if best is None or sil > best[2]:
                best = (algo, k, float(sil), model)

    algo, k, sil, model = best
    print(f"Best: {algo} (k={k}) silhouette={sil:.4f}")
    os.makedirs(OUT, exist_ok=True)
    arrays = {'scaler_std': np.array(scaler_model.std.toArray())}
    if algo == 'GaussianMixture':
        arrays['weights'] = np.array(model.weights)
        g = model.gaussiansDF.collect()
        arrays['means'] = np.array([r['mean'].toArray() for r in g])
        arrays['covariances'] = np.array([r['cov'].toArray() for r in g])
    else:
        arrays['centers'] = np.array([c for c in model.clusterCenters()])
    preds = model.transform(scaled).select('prediction').toPandas()['prediction'].to_numpy()
    arrays['predictions'] = preds  # row-aligned with cleaned data; used to verify the sklearn port
    np.savez(os.path.join(OUT, 'spark_clusters.npz'), **arrays)
    counts = {int(c): int((preds == c).sum()) for c in sorted(set(preds))}
    print(f"Spark cluster sizes: {counts}")
    with open(os.path.join(OUT, 'spark_clustering.json'), 'w') as f:
        json.dump({'best_algorithm': algo, 'k': k, 'silhouette': round(sil, 4),
                   'silhouette_metric': 'Spark ClusteringEvaluator (squaredEuclidean)',
                   'cluster_sizes': counts,
                   'comparison': results}, f, indent=2)
    spark.stop()


if __name__ == '__main__':
    main()

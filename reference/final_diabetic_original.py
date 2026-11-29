# ===== CELL 0 =====
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, count, avg, sum as spark_sum, lit
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans, BisectingKMeans, GaussianMixture
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.classification import MultilayerPerceptronClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ===== CELL 1 =====
medical_colors = {'primary': '#087CA7', 'secondary': '#685D98', 'success': '#95C623', 'warning': '#E98A15', 'danger': '#A40606', 'neutral': '#D2F898', 'accent1': '#92B9BD', 'accent2': '#FFB5C2', 'accent3': '#B0D0D3'}

cluster_colors = ['#FFC857', '#D81159', '#966B9D', '#9BD1E5', '#033860']
risk_colors = {
    'Low Risk': '#1B9AAA',
    'Medium Risk': '#FF8811',
    'High Risk': '#EC0B43'
}

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette(cluster_colors)

# ===== CELL 2 =====
spark = SparkSession.builder \
    .appName("DiabetesAnalysis") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# ===== CELL 3 =====
# DATA LOADING & CLEANING
df = spark.read.csv("diabetic_data.csv", header=True, inferSchema=True)
initial_count = df.count()

print(f"Dataset: {initial_count:,} records, {len(df.columns)} columns")
print(f"Source: 130 US hospitals (1999-2008)\n")

print("Sample Data:")
df.show(5, truncate=False)

print("\nMissing Values:")
df.select([count(when(col(c).isNull() | (col(c) == '?'), c)).alias(c) for c in df.columns[:10]]).show()

columns_to_drop = ['encounter_id', 'patient_nbr', 'weight', 'payer_code',
                   'medical_specialty', 'admission_type_id', 'discharge_disposition_id', 'admission_source_id']
df_clean = df.drop(*columns_to_drop)

for col_name in df_clean.columns:
    df_clean = df_clean.withColumn(col_name, when(col(col_name) == '?', None).otherwise(col(col_name)))

df_clean = df_clean.na.drop(subset=['race', 'gender', 'age'])
print(f"\nAfter cleaning: {df_clean.count():,} records ({df_clean.count()/initial_count*100:.1f}% retained)\n")


# ===== CELL 4 =====
# FEATURE ENGINEERING

df_clean = df_clean.withColumn(
    'severity_score',
    col('time_in_hospital') * 0.4 + col('num_procedures') * 0.3 + col('num_medications') * 0.2 +
    col('number_emergency') * 3.0 + col('number_inpatient') * 2.0 + col('number_diagnoses') * 0.25
).withColumn(
    'age_numeric',
    when(col('age') == '[0-10)', 5).when(col('age') == '[10-20)', 15).when(col('age') == '[20-30)', 25)
    .when(col('age') == '[30-40)', 35).when(col('age') == '[40-50)', 45).when(col('age') == '[50-60)', 55)
    .when(col('age') == '[60-70)', 65).when(col('age') == '[70-80)', 75).when(col('age') == '[80-90)', 85).otherwise(95)
).withColumn(
    'utilization_score', col('number_outpatient') * 0.5 + col('number_emergency') * 2.0 + col('number_inpatient') * 3.0
).withColumn('gender_numeric', when(col('gender') == 'Male', 1).otherwise(0))

med_columns = ['metformin', 'repaglinide', 'nateglinide', 'chlorpropamide', 'glimepiride',
               'glipizide', 'glyburide', 'pioglitazone', 'rosiglitazone', 'insulin', 'glyburide-metformin']

med_complexity_expr = lit(0)
for med_col in med_columns:
    if med_col in df_clean.columns:
        med_complexity_expr = med_complexity_expr + when(col(med_col).isin(['Up', 'Down', 'Steady']), 1).otherwise(0)

df_clean = df_clean.withColumn('medication_complexity', med_complexity_expr).withColumn(
    'readmission_risk', when(col('readmitted') == '<30', 2).when(col('readmitted') == '>30', 1).otherwise(0)
)



# ===== CELL 5 =====
# CLUSTERING
clustering_features = ['age_numeric', 'time_in_hospital', 'num_procedures', 'num_medications',
                      'number_diagnoses', 'number_emergency', 'number_inpatient', 'number_outpatient',
                      'severity_score', 'utilization_score', 'medication_complexity', 'gender_numeric']

assembler = VectorAssembler(inputCols=clustering_features, outputCol='features')
df_assembled = assembler.transform(df_clean)

scaler = StandardScaler(inputCol='features', outputCol='scaled_features', withStd=True, withMean=False)
df_scaled = scaler.fit(df_assembled).transform(df_assembled)

k_values = [3, 4, 5]
algorithms = ['KMeans', 'BisectingKMeans', 'GaussianMixture']
clustering_results = []
evaluator = ClusteringEvaluator(featuresCol='scaled_features', metricName='silhouette')

print("Clustering Comparison:")
for algorithm in algorithms:
    for k in k_values:
        if algorithm == 'KMeans':
            model = KMeans(k=k, featuresCol='scaled_features', seed=42, maxIter=50)
        elif algorithm == 'BisectingKMeans':
            model = BisectingKMeans(k=k, featuresCol='scaled_features', seed=42, maxIter=50)
        else:
            model = GaussianMixture(k=k, featuresCol='scaled_features', seed=42, maxIter=50)

        fitted_model = model.fit(df_scaled)
        predictions = fitted_model.transform(df_scaled)
        silhouette = evaluator.evaluate(predictions)
        clustering_results.append({'algorithm': algorithm, 'k': k, 'silhouette': silhouette, 'model': fitted_model})
        print(f"  {algorithm} (k={k}): {silhouette:.6f}")

best_result = max(clustering_results, key=lambda x: x['silhouette'])
print(f"\n✓ Best: {best_result['algorithm']} (k={best_result['k']}) - Silhouette: {best_result['silhouette']:.6f}\n")

df_clustered = best_result['model'].transform(df_scaled).withColumnRenamed('prediction', 'cluster')



# ===== CELL 6 =====
# CLUSTER ANALYSIS
cluster_stats = df_clustered.groupBy('cluster').agg(
    count('*').alias('patient_count'), avg('age_numeric').alias('avg_age'),
    avg('severity_score').alias('avg_severity'), avg('utilization_score').alias('avg_utilization'),
    avg('medication_complexity').alias('avg_med_complexity'),
    spark_sum(when(col('readmitted') == '<30', 1).otherwise(0)).alias('readmit_30_count')
).orderBy('cluster').withColumn('readmit_30_rate', (col('readmit_30_count') / col('patient_count') * 100))

cluster_stats_pd = cluster_stats.toPandas()
cluster_profiles = {}

print("Cluster Profiles:")
for idx, row in cluster_stats_pd.iterrows():
    cid = int(row['cluster'])
    age_cat = "Elderly" if row['avg_age'] > 70 else "Senior" if row['avg_age'] > 60 else "Middle-Aged" if row['avg_age'] > 50 else "Young Adult"
    risk_cat = "Very High Risk" if row['readmit_30_rate'] > 20 else "High Risk" if row['readmit_30_rate'] > 15 else "Moderate Risk" if row['readmit_30_rate'] > 10 else "Low Risk"
    severity_mod = "Critical" if row['avg_severity'] > 25 else "Complex" if row['avg_severity'] > 15 else "Standard"

    cluster_profiles[cid] = {
        'name': f"{age_cat} {severity_mod} {risk_cat}",
        'count': int(row['patient_count']),
        'avg_age': row['avg_age'],
        'severity': row['avg_severity'],
        'readmit_rate': row['readmit_30_rate'],
        'med_complexity': row['avg_med_complexity'],
        'utilization': row['avg_utilization']
    }


    print(f"  Cluster {cid}: {cluster_profiles[cid]['name']}")
    print(f"    Patients: {cluster_profiles[cid]['count']:,}")
    print(f"    Avg Age: {cluster_profiles[cid]['avg_age']:.1f} years")
    print(f"    Severity: {cluster_profiles[cid]['severity']:.2f}")
    print(f"    30-Day Readmit: {cluster_profiles[cid]['readmit_rate']:.1f}%")

print()



# ===== CELL 7 =====
# CLUSTER VISUALIZATION
# Convert to Pandas for visualization
viz_data = df_clustered.select(
    'cluster', 'age_numeric', 'severity_score', 'utilization_score',
    'medication_complexity', 'readmitted'
).toPandas()

# Create a 2x2 grid of visualizations
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Patient Cluster Analysis - Multi-Dimensional View',
             fontsize=18, fontweight='bold', y=0.995)

# Plot 1: Age vs Severity (Most Important)
for cluster_id in sorted(viz_data['cluster'].unique()):
    cluster_data = viz_data[viz_data['cluster'] == cluster_id]
    axes[0, 0].scatter(
        cluster_data['age_numeric'],
        cluster_data['severity_score'],
        c=cluster_colors[cluster_id],
        label=f"Cluster {cluster_id}: {cluster_profiles[cluster_id]['name']}",
        alpha=0.6,
        s=80,
        edgecolors='white',
        linewidth=0.5
    )
axes[0, 0].set_xlabel('Age (years)', fontsize=12, fontweight='bold')
axes[0, 0].set_ylabel('Severity Score', fontsize=12, fontweight='bold')
axes[0, 0].set_title('Age vs Disease Severity', fontsize=14, fontweight='bold')
axes[0, 0].legend(loc='upper left', fontsize=9, framealpha=0.9)
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Severity vs Utilization
for cluster_id in sorted(viz_data['cluster'].unique()):
    cluster_data = viz_data[viz_data['cluster'] == cluster_id]
    axes[0, 1].scatter(
        cluster_data['severity_score'],
        cluster_data['utilization_score'],
        c=cluster_colors[cluster_id],
        label=f"Cluster {cluster_id}",
        alpha=0.6,
        s=80,
        edgecolors='white',
        linewidth=0.5
    )
axes[0, 1].set_xlabel('Severity Score', fontsize=12, fontweight='bold')
axes[0, 1].set_ylabel('Healthcare Utilization', fontsize=12, fontweight='bold')
axes[0, 1].set_title('Severity vs Healthcare Utilization', fontsize=14, fontweight='bold')
axes[0, 1].legend(loc='upper left', fontsize=9, framealpha=0.9)
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Age vs Medication Complexity
for cluster_id in sorted(viz_data['cluster'].unique()):
    cluster_data = viz_data[viz_data['cluster'] == cluster_id]
    axes[1, 0].scatter(
        cluster_data['age_numeric'],
        cluster_data['medication_complexity'],
        c=cluster_colors[cluster_id],
        label=f"Cluster {cluster_id}",
        alpha=0.6,
        s=80,
        edgecolors='white',
        linewidth=0.5
    )
axes[1, 0].set_xlabel('Age (years)', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('Medication Complexity', fontsize=12, fontweight='bold')
axes[1, 0].set_title('Age vs Medication Complexity', fontsize=14, fontweight='bold')
axes[1, 0].legend(loc='upper left', fontsize=9, framealpha=0.9)
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Cluster Size Distribution (Bar Chart)
cluster_sizes = viz_data.groupby('cluster').size()
bars = axes[1, 1].bar(
    cluster_sizes.index.astype(str),
    cluster_sizes.values,
    color=[cluster_colors[i] for i in cluster_sizes.index],
    edgecolor='white',
    linewidth=2,
    alpha=0.8
)
# Add value labels on bars
for i, (bar, size) in enumerate(zip(bars, cluster_sizes.values)):
    height = bar.get_height()
    axes[1, 1].text(
        bar.get_x() + bar.get_width()/2.,
        height,
        f'{size:,}\n({size/len(viz_data)*100:.1f}%)',
        ha='center',
        va='bottom',
        fontsize=11,
        fontweight='bold'
    )
axes[1, 1].set_xlabel('Cluster', fontsize=12, fontweight='bold')
axes[1, 1].set_ylabel('Number of Patients', fontsize=12, fontweight='bold')
axes[1, 1].set_title('Patient Distribution Across Clusters', fontsize=14, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()
print()

# ===== CELL 8 =====
# ANN WITH INTERACTION FEATURES

df_clustered = df_clustered.withColumn('age_severity_interaction', col('age_numeric') * col('severity_score') / 100) \
    .withColumn('medication_utilization_interaction', col('medication_complexity') * col('utilization_score') / 10) \
    .withColumn('age_medication_interaction', col('age_numeric') * col('medication_complexity') / 10) \
    .withColumn('severity_utilization_interaction', col('severity_score') * col('utilization_score') / 100)

ann_features = ['severity_score', 'age_numeric', 'utilization_score', 'medication_complexity', 'gender_numeric',
                'age_severity_interaction', 'medication_utilization_interaction',
                'age_medication_interaction', 'severity_utilization_interaction']

df_for_ann = df_clustered.select(
    ann_features + ['readmission_risk', 'cluster'] + med_columns +
    ['age', 'race', 'gender', 'time_in_hospital', 'num_medications', 'number_diagnoses', 'readmitted']
).na.drop()

ann_assembler = VectorAssembler(inputCols=ann_features, outputCol='ann_features')
df_ann = ann_assembler.transform(df_for_ann)
ann_scaler = StandardScaler(inputCol='ann_features', outputCol='ann_scaled_features', withStd=True, withMean=False)
df_ann_scaled = ann_scaler.fit(df_ann).transform(df_ann)

train_data, test_data = df_ann_scaled.randomSplit([0.8, 0.2], seed=42)
layers = [9, 20, 16, 12, 3]

print(f"ANN Architecture: {layers}")
print(f"  Input: {layers[0]} neurons (5 base + 4 interaction)")
print(f"  Hidden: {layers[1]} → {layers[2]} → {layers[3]} neurons")
print(f"  Output: {layers[4]} neurons (3 risk classes)\n")

ann_trainer = MultilayerPerceptronClassifier(
    layers=layers, featuresCol='ann_scaled_features', labelCol='readmission_risk',
    maxIter=400, blockSize=128, seed=42, stepSize=0.008, solver='l-bfgs'
)

ann_model = ann_trainer.fit(train_data)
predictions = ann_model.transform(test_data)

evaluator_acc = MulticlassClassificationEvaluator(labelCol='readmission_risk', predictionCol='prediction', metricName='accuracy')
evaluator_f1 = MulticlassClassificationEvaluator(labelCol='readmission_risk', predictionCol='prediction', metricName='f1')

accuracy = evaluator_acc.evaluate(predictions)
f1_score = evaluator_f1.evaluate(predictions)

print(f"ANN Performance:")
print(f"  Accuracy: {accuracy*100:.2f}% | F1 Score: {f1_score:.4f}\n")

df_with_risk = ann_model.transform(df_ann_scaled) \
    .withColumnRenamed('prediction', 'ann_risk_prediction') \
    .withColumn('ann_risk_label', when(col('ann_risk_prediction') == 0, 'Low Risk')
                .when(col('ann_risk_prediction') == 1, 'Medium Risk').otherwise('High Risk')) \
    .distinct().cache()



# ===== CELL 9 =====
# DRUG RECOMMENDATIONS

available_meds = [med for med in med_columns if med in df_with_risk.columns]
enhanced_recommendations = {}

for cluster_id in range(best_result['k']):
    cluster_data = df_with_risk.filter(col('cluster') == cluster_id)
    med_effectiveness = []

    for med in available_meds:
        med_users = cluster_data.filter(col(med).isin(['Up', 'Down', 'Steady']))
        med_count = med_users.count()

        if med_count >= 10:
            success_count = med_users.filter(col('readmitted') != '<30').count()
            success_rate = (success_count / med_count) * 100
            avg_risk = med_users.agg(avg('ann_risk_prediction')).collect()[0][0]
            adjusted_score = success_rate * (1.0 - (avg_risk / 2.0) * 0.3)

            med_effectiveness.append({
                'medication': med, 'users': med_count, 'base_success_rate': success_rate,
                'avg_ann_risk': avg_risk, 'risk_adjusted_score': adjusted_score
            })

    med_effectiveness.sort(key=lambda x: x['risk_adjusted_score'], reverse=True)
    enhanced_recommendations[cluster_id] = med_effectiveness



# ===== CELL 10 =====
# FINAL RECOMMENDATIONS OUTPUT

for cluster_id in range(best_result['k']):
    profile = cluster_profiles[cluster_id]
    print(f"CLUSTER {cluster_id}: {profile['name'].upper()}")
    print(f"  Patients: {profile['count']:,} | Age: {profile['avg_age']:.1f}y | Readmit: {profile['readmit_rate']:.2f}%\n")

    if cluster_id in enhanced_recommendations and len(enhanced_recommendations[cluster_id]) > 0:
        recs = enhanced_recommendations[cluster_id][:5]
        print(f"{'Rank':<6}{'Medication':<20}{'Base %':<10}{'Risk-Adj %':<12}{'Users':<10}")
        print("-" * 58)
        for i, rec in enumerate(recs, 1):
            print(f"{i:<6}{rec['medication']:<20}{rec['base_success_rate']:>6.1f}%{'':<3}{rec['risk_adjusted_score']:>6.1f}%{'':<5}{rec['users']:<10}")
    print()

# Base % = (Patients who did NOT readmit within 30 days / Total users) × 100
# Takes Base % and adjusts for patient risk using ANN predictions

# ===== CELL 11 =====
# VISUALIZATION CLUSTERING ALGORITHM COMPARISON

fig, ax = plt.subplots(figsize=(14, 7))
results_df = pd.DataFrame([{
    'Algorithm': f"{r['algorithm']}\n(k={r['k']})",
    'Silhouette Score': r['silhouette']
} for r in clustering_results])

# Create gradient colors - best algorithm gets brightest color
colors_list = []
max_idx = results_df['Silhouette Score'].idxmax()
for i in range(len(results_df)):
    if i == max_idx:
        colors_list.append(medical_colors['success'])  # Best #95C623 Green
    elif results_df['Silhouette Score'].iloc[i] > 0.5:
        colors_list.append(medical_colors['primary'])  # Good 087CA7 blue
    else:
        colors_list.append(medical_colors['neutral'])  # Poor D2F898 light green

bars = ax.bar(range(len(results_df)), results_df['Silhouette Score'],
              color=colors_list, edgecolor='white', linewidth=2, alpha=0.85)

ax.set_xticks(range(len(results_df)))
ax.set_xticklabels(results_df['Algorithm'], rotation=45, ha='right', fontsize=11)
ax.set_ylabel('Silhouette Score', fontsize=13, fontweight='bold')
ax.set_title('Clustering Algorithm Performance Comparison',
             fontsize=16, fontweight='bold', pad=20)
ax.grid(True, alpha=0.3, axis='y', linestyle='--')

# Add value labels on bars
for i, (bar, score) in enumerate(zip(bars, results_df['Silhouette Score'])):
    height = bar.get_height()
    label = f'{score:.4f}'
    color = 'white' if i == max_idx else 'black'
    ax.text(bar.get_x() + bar.get_width()/2., height,
           label, ha='center', va='bottom',
           fontsize=11, fontweight='bold', color=color)

# Add a subtle background
ax.set_facecolor('#F8F9FA')
fig.patch.set_facecolor('white')

plt.tight_layout()
plt.show()
print()




# ===== CELL 12 =====
# VISUALIZATION ANN RISK DISTRIBUTION

risk_data = df_with_risk.groupBy('ann_risk_label').count().toPandas()
fig, ax = plt.subplots(figsize=(12, 7))

bars = ax.bar(
    risk_data['ann_risk_label'],
    risk_data['count'],
    color=[risk_colors.get(x, medical_colors['neutral']) for x in risk_data['ann_risk_label']],
    edgecolor='white',
    linewidth=3,
    alpha=0.85
)

# Add value labels
for bar in bars:
    height = bar.get_height()
    percentage = height/risk_data['count'].sum()*100
    ax.text(
        bar.get_x() + bar.get_width()/2.,
        height,
        f'{int(height):,}\n({percentage:.1f}%)',
        ha='center',
        va='bottom',
        fontsize=13,
        fontweight='bold'
    )

ax.set_xlabel('ANN Risk Prediction', fontsize=13, fontweight='bold')
ax.set_ylabel('Number of Patients', fontsize=13, fontweight='bold')
ax.set_title(f'Patient Risk Distribution (ANN Accuracy: {accuracy*100:.1f}%)',
             fontsize=16, fontweight='bold', pad=20)
ax.grid(True, alpha=0.3, axis='y', linestyle='--')

# Add background
ax.set_facecolor('#F8F9FA')
fig.patch.set_facecolor('white')

plt.tight_layout()
plt.show()
print()



# ===== CELL 13 =====
# VISUALIZATION CLUSTER CHARACTERISTICS HEATMAP

fig, ax = plt.subplots(figsize=(12, 6))
# Prepare data for heatmap
heatmap_data = cluster_stats_pd[['cluster', 'avg_age', 'avg_severity',
                                  'avg_med_complexity', 'readmit_30_rate']].copy()
heatmap_data.columns = ['Cluster', 'Avg Age', 'Avg Severity',
                        'Med Complexity', 'Readmit Rate (%)']
heatmap_data = heatmap_data.set_index('Cluster')

# Normalize data for better color contrast
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
heatmap_normalized = pd.DataFrame(
    scaler.fit_transform(heatmap_data),
    columns=heatmap_data.columns,
    index=heatmap_data.index
)

# Create heatmap with custom colors
sns.heatmap(
    heatmap_normalized.T,
    annot=heatmap_data.T,
    fmt='.1f',
    cmap='RdYlGn_r',  # Red-Yellow-Green (reversed)
    cbar_kws={'label': 'Normalized Value'},
    linewidths=2,
    linecolor='white',
    square=False,
    ax=ax,
    vmin=0,
    vmax=1
)

ax.set_title('Cluster Characteristics Heatmap', fontsize=16, fontweight='bold', pad=20)
ax.set_xlabel('Cluster ID', fontsize=13, fontweight='bold')
ax.set_ylabel('Metrics', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.show()
print()

# ===== CELL 14 =====
# SUMMARY

print(f"\n Algorithm: {best_result['algorithm']} (k={best_result['k']}) | Silhouette: {best_result['silhouette']:.4f}")
print(f" ANN: {layers} | Accuracy: {accuracy*100:.2f}% | F1: {f1_score:.4f}")
print(f" Dataset: {df_with_risk.count():,} patients")
print(f" Features: 9 (5 base + 4 interaction)")
print(f" Medication Recommendations: {sum(len(recs) for recs in enhanced_recommendations.values())} total\n")

spark.stop()

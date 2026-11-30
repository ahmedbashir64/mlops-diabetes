from datetime import timedelta

from entities import encounter
from feast import FeatureView, Field
from feast.types import Float64, Int64

from features import OWNER, TTL_DAYS, encounter_source

TAGS = {"owner": OWNER, "transformations": "src/features/preprocessing.py", "pii": "none"}

# Inputs to the patient-clustering model (12 features)
clustering_features = FeatureView(
    name="clustering_features",
    entities=[encounter],
    ttl=timedelta(days=TTL_DAYS),
    schema=[
        Field(name="age_numeric", dtype=Float64), Field(name="time_in_hospital", dtype=Int64),
        Field(name="num_procedures", dtype=Int64), Field(name="num_medications", dtype=Int64),
        Field(name="number_diagnoses", dtype=Int64), Field(name="number_emergency", dtype=Int64),
        Field(name="number_inpatient", dtype=Int64), Field(name="number_outpatient", dtype=Int64),
        Field(name="severity_score", dtype=Float64), Field(name="utilization_score", dtype=Float64),
        Field(name="medication_complexity", dtype=Int64), Field(name="gender_numeric", dtype=Int64),
    ],
    source=encounter_source,
    online=True,
    tags=TAGS,
    description="Patient-level clinical utilisation features for GMM clustering",
)

# Extra interaction features used only by the ANN readmission-risk model
risk_interaction_features = FeatureView(
    name="risk_interaction_features",
    entities=[encounter],
    ttl=timedelta(days=TTL_DAYS),
    schema=[
        Field(name="age_severity_interaction", dtype=Float64),
        Field(name="medication_utilization_interaction", dtype=Float64),
        Field(name="age_medication_interaction", dtype=Float64),
        Field(name="severity_utilization_interaction", dtype=Float64),
    ],
    source=encounter_source,
    online=True,
    tags=TAGS,
    description="Interaction features for the ANN (age x severity, etc.)",
)

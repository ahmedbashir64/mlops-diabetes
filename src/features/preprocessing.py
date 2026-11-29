"""Feature engineering ported 1:1 from 'Final diabetic.ipynb' (PySpark -> pandas).
Shared by training and serving so both compute features identically (no train/serve skew).

Run:  python -m src.features.preprocessing   -> data/processed/features.parquet
"""
import sys

import pandas as pd

from src.config import ROOT, load_params
from src.data.ingestion import load_raw

ID_COLUMNS = ['encounter_id', 'patient_nbr']   # kept for lineage / Feast entity key, never used as features

MED_COLUMNS = ['metformin', 'repaglinide', 'nateglinide', 'chlorpropamide', 'glimepiride',
               'glipizide', 'glyburide', 'pioglitazone', 'rosiglitazone', 'insulin',
               'glyburide-metformin']

CLUSTERING_FEATURES = ['age_numeric', 'time_in_hospital', 'num_procedures', 'num_medications',
                       'number_diagnoses', 'number_emergency', 'number_inpatient', 'number_outpatient',
                       'severity_score', 'utilization_score', 'medication_complexity', 'gender_numeric']

ANN_FEATURES = ['severity_score', 'age_numeric', 'utilization_score', 'medication_complexity',
                'gender_numeric', 'age_severity_interaction', 'medication_utilization_interaction',
                'age_medication_interaction', 'severity_utilization_interaction']

NUMERIC_INPUTS = ['time_in_hospital', 'num_procedures', 'num_medications', 'number_outpatient',
                  'number_emergency', 'number_inpatient', 'number_diagnoses']
REQUIRED_INPUTS = ['age', 'gender'] + NUMERIC_INPUTS   # medication fields optional (default "No")

AGE_MAP = {'[0-10)': 5, '[10-20)': 15, '[20-30)': 25, '[30-40)': 35, '[40-50)': 45,
           '[50-60)': 55, '[60-70)': 65, '[70-80)': 75, '[80-90)': 85}
RISK_LABELS = {0: 'Low Risk', 1: 'Medium Risk', 2: 'High Risk'}
ACTIVE_DOSES = ('Up', 'Down', 'Steady')


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Notebook cell 3: drop admin columns (ids kept for lineage), '?' -> null, drop rows missing race/gender/age."""
    drop = ['weight', 'payer_code', 'medical_specialty',
            'admission_type_id', 'discharge_disposition_id', 'admission_source_id']
    out = df.drop(columns=[c for c in drop if c in df.columns]).replace('?', pd.NA)
    return out.dropna(subset=['race', 'gender', 'age']).reset_index(drop=True)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Notebook cells 4 + 8: severity/utilization/complexity scores + 4 interaction features."""
    out = df.copy()
    for c in NUMERIC_INPUTS:
        out[c] = pd.to_numeric(out[c])
    for m in MED_COLUMNS:
        if m not in out.columns:
            out[m] = 'No'
    out['severity_score'] = (out['time_in_hospital'] * 0.4 + out['num_procedures'] * 0.3 +
                             out['num_medications'] * 0.2 + out['number_emergency'] * 3.0 +
                             out['number_inpatient'] * 2.0 + out['number_diagnoses'] * 0.25)
    out['age_numeric'] = out['age'].map(AGE_MAP).fillna(95)          # notebook: otherwise(95)
    out['utilization_score'] = (out['number_outpatient'] * 0.5 + out['number_emergency'] * 2.0 +
                                out['number_inpatient'] * 3.0)
    out['gender_numeric'] = (out['gender'] == 'Male').astype(int)
    out['medication_complexity'] = sum(out[m].isin(ACTIVE_DOSES).astype(int) for m in MED_COLUMNS)
    out['age_severity_interaction'] = out['age_numeric'] * out['severity_score'] / 100
    out['medication_utilization_interaction'] = out['medication_complexity'] * out['utilization_score'] / 10
    out['age_medication_interaction'] = out['age_numeric'] * out['medication_complexity'] / 10
    out['severity_utilization_interaction'] = out['severity_score'] * out['utilization_score'] / 100
    if 'readmitted' in out.columns:
        out['readmission_risk'] = out['readmitted'].map({'<30': 2, '>30': 1}).fillna(0).astype(int)
    return out


def profile_name(avg_age: float, avg_severity: float, readmit_rate: float) -> str:
    """Notebook cell 6 naming rules."""
    age = ("Elderly" if avg_age > 70 else "Senior" if avg_age > 60
           else "Middle-Aged" if avg_age > 50 else "Young Adult")
    sev = "Critical" if avg_severity > 25 else "Complex" if avg_severity > 15 else "Standard"
    risk = ("Very High Risk" if readmit_rate > 20 else "High Risk" if readmit_rate > 15
            else "Moderate Risk" if readmit_rate > 10 else "Low Risk")
    return f"{age} {sev} {risk}"


def main() -> int:
    params = load_params()
    df = engineer(clean(load_raw(params["data"]["raw_path"])))
    out = ROOT / params["data"]["processed_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Wrote {len(df):,} rows x {df.shape[1]} cols -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

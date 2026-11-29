"""Unit tests for feature engineering (formulas must match the original notebook)."""
import pandas as pd
import pytest

from src.features.preprocessing import ANN_FEATURES, CLUSTERING_FEATURES, clean, engineer, profile_name

BASE = {"age": "[70-80)", "gender": "Male", "time_in_hospital": 5, "num_procedures": 2,
        "num_medications": 10, "number_outpatient": 2, "number_emergency": 1,
        "number_inpatient": 3, "number_diagnoses": 8, "metformin": "Steady", "insulin": "Up"}


def test_severity_formula():
    f = engineer(pd.DataFrame([BASE])).iloc[0]
    assert f["severity_score"] == pytest.approx(5 * 0.4 + 2 * 0.3 + 10 * 0.2 + 1 * 3.0 + 3 * 2.0 + 8 * 0.25)


def test_utilization_and_demographics():
    f = engineer(pd.DataFrame([BASE])).iloc[0]
    assert f["utilization_score"] == pytest.approx(2 * 0.5 + 1 * 2.0 + 3 * 3.0)
    assert f["age_numeric"] == 75 and f["gender_numeric"] == 1


def test_medication_complexity_counts_active_doses_only():
    f = engineer(pd.DataFrame([{**BASE, "glipizide": "No", "glyburide": "Down"}])).iloc[0]
    assert f["medication_complexity"] == 3      # metformin Steady, insulin Up, glyburide Down


def test_missing_medications_default_to_no():
    rec = {k: v for k, v in BASE.items() if k not in ("metformin", "insulin")}
    assert engineer(pd.DataFrame([rec])).iloc[0]["medication_complexity"] == 0


def test_unknown_age_maps_to_95_like_notebook():
    assert engineer(pd.DataFrame([{**BASE, "age": "[90-100)"}])).iloc[0]["age_numeric"] == 95


def test_interaction_features():
    f = engineer(pd.DataFrame([BASE])).iloc[0]
    assert f["age_severity_interaction"] == pytest.approx(f["age_numeric"] * f["severity_score"] / 100)
    assert f["severity_utilization_interaction"] == pytest.approx(
        f["severity_score"] * f["utilization_score"] / 100)


def test_feature_sets_complete_and_numeric():
    f = engineer(pd.DataFrame([BASE]))
    assert len(ANN_FEATURES) == 9 and len(CLUSTERING_FEATURES) == 12
    assert f[ANN_FEATURES + CLUSTERING_FEATURES].notna().all().all()


def test_target_encoding():
    df = pd.DataFrame([{**BASE, "readmitted": r} for r in ("<30", ">30", "NO")])
    assert engineer(df)["readmission_risk"].tolist() == [2, 1, 0]


def test_clean_drops_rows_missing_race_and_keeps_ids():
    df = pd.DataFrame([{**BASE, "race": "?", "encounter_id": 1, "patient_nbr": 9},
                       {**BASE, "race": "Asian", "encounter_id": 2, "patient_nbr": 9}])
    out = clean(df)
    assert out["encounter_id"].tolist() == [2] and "patient_nbr" in out


def test_profile_naming_rules():
    assert profile_name(50.1, 32.07, 35.4) == "Middle-Aged Critical Very High Risk"   # report cluster 0
    assert profile_name(47.9, 31.3, 32.1) == "Young Adult Critical Very High Risk"
    assert profile_name(66.1, 8.8, 10.9) == "Senior Standard Moderate Risk"

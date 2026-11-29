"""Data tests: schema, missing values, types, invalid records."""
from src.data.validation import validate
from tests.conftest import needs_data


@needs_data
def test_raw_sample_schema_ok(raw_sample):
    report = validate(raw_sample)
    schema_errors = [e for e in report["errors"] if not e.startswith("too few rows")]
    assert schema_errors == []


@needs_data
def test_rejects_invalid_age(raw_sample):
    bad = raw_sample.copy()
    bad.loc[0, "age"] = "[200-210)"
    assert any(e.startswith("age") for e in validate(bad)["errors"])


@needs_data
def test_rejects_negative_counts(raw_sample):
    bad = raw_sample.copy()
    bad.loc[0, "num_medications"] = -3
    assert any("num_medications" in e for e in validate(bad)["errors"])


@needs_data
def test_rejects_unknown_target(raw_sample):
    bad = raw_sample.copy()
    bad.loc[0, "readmitted"] = "maybe"
    assert any("readmitted" in e for e in validate(bad)["errors"])


@needs_data
def test_rejects_duplicate_encounters(raw_sample):
    bad = raw_sample.copy()
    bad.loc[1, "encounter_id"] = bad.loc[0, "encounter_id"]
    assert any("encounter_id" in e for e in validate(bad)["errors"])


@needs_data
def test_too_few_rows_flagged(raw_sample):
    assert any("too few rows" in e for e in validate(raw_sample.head(10))["errors"])

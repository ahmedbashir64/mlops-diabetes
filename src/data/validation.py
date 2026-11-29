"""Schema + data-quality validation of the raw dataset (Pandera).

Run:  python -m src.data.validation      (exit code 1 on failure -> blocks the pipeline)
"""
import json
import sys

import pandas as pd
import pandera as pa
from pandera import Check, Column

from src.config import REPORTS_DIR, load_params
from src.data.ingestion import load_raw

AGE_BRACKETS = [f"[{i}-{i+10})" for i in range(0, 100, 10)]
DOSES = ["No", "Up", "Down", "Steady"]
MEDS = ['metformin', 'repaglinide', 'nateglinide', 'chlorpropamide', 'glimepiride',
        'glipizide', 'glyburide', 'pioglitazone', 'rosiglitazone', 'insulin', 'glyburide-metformin']
COUNTS = ['num_procedures', 'num_medications', 'number_outpatient', 'number_emergency',
          'number_inpatient', 'num_lab_procedures']

RAW_SCHEMA = pa.DataFrameSchema(
    {
        "encounter_id": Column(int, Check.ge(0), unique=True),
        "patient_nbr": Column(int, Check.ge(0)),
        "race": Column(str, nullable=True),
        "gender": Column(str, Check.isin(["Male", "Female", "Unknown/Invalid"])),
        "age": Column(str, Check.isin(AGE_BRACKETS)),
        "time_in_hospital": Column(int, Check.in_range(1, 14)),
        "number_diagnoses": Column(int, Check.in_range(1, 16)),
        **{c: Column(int, Check.ge(0)) for c in COUNTS},
        **{m: Column(str, Check.isin(DOSES)) for m in MEDS},
        "readmitted": Column(str, Check.isin(["NO", "<30", ">30"])),
    },
    strict=False,   # other columns allowed
    coerce=False,
)

MIN_ROWS = 50_000
MAX_MISSING_RACE_PCT = 5.0


def validate(df: pd.DataFrame) -> dict:
    report = {"rows": int(len(df)), "columns": int(df.shape[1]), "errors": []}
    try:
        RAW_SCHEMA.validate(df, lazy=True)
    except pa.errors.SchemaErrors as e:
        fc = e.failure_cases
        report["errors"] += [f"{r.column}: {r.check} (e.g. {r.failure_case})"
                             for r in fc.drop_duplicates(["column", "check"]).head(20).itertuples()]
    if len(df) < MIN_ROWS:
        report["errors"].append(f"too few rows: {len(df)} < {MIN_ROWS}")
    missing_race = float((df["race"].isna() | (df["race"] == "?")).mean() * 100)
    report["missing_race_pct"] = round(missing_race, 2)
    if missing_race > MAX_MISSING_RACE_PCT:
        report["errors"].append(f"race missing {missing_race:.1f}% > {MAX_MISSING_RACE_PCT}%")
    report["class_balance"] = df["readmitted"].value_counts(normalize=True).round(4).to_dict()
    report["passed"] = not report["errors"]
    return report


def main() -> int:
    params = load_params()
    report = validate(load_raw(params["data"]["raw_path"]))
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "data_validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

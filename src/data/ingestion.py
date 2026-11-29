"""Data ingestion: load the raw UCI Diabetes 130-US Hospitals CSV.

Local path today; Airflow will later fetch from S3 into the same path before this runs.
"""
from pathlib import Path

import pandas as pd

from src.config import ROOT


def load_raw(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `dvc pull` first")
    return pd.read_csv(path, low_memory=False)

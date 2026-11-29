import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
RAW = ROOT / "data" / "raw" / "diabetic_data.csv"

needs_models = pytest.mark.skipif(not (MODEL_DIR / "artifacts.json").exists(),
                                  reason="models not trained - run `dvc repro` first")
needs_data = pytest.mark.skipif(not RAW.exists(), reason="raw data missing - run `dvc pull`")


@pytest.fixture(scope="session")
def sample_patient():
    return json.loads((ROOT / "sample_request.json").read_text())


@pytest.fixture(scope="session")
def raw_sample():
    return pd.read_csv(RAW, nrows=2000, low_memory=False)

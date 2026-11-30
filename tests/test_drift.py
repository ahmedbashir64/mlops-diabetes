"""Drift detection tests: no drift on a same-distribution sample, drift on the simulated scenario."""
import pandas as pd
import pytest

from src.config import ROOT, load_params
from src.monitoring.drift import simulate_drift, statistical_drift

PROCESSED = ROOT / load_params()["data"]["processed_path"]
pytestmark = pytest.mark.skipif(not PROCESSED.exists(), reason="run `dvc repro` first")


@pytest.fixture(scope="module")
def ref():
    return pd.read_parquet(PROCESSED)


def test_no_drift_on_same_distribution(ref):
    assert statistical_drift(ref, ref.sample(5000, random_state=3))["drift_share"] < 0.3


def test_simulated_scenario_drifts(ref):
    res = statistical_drift(ref, simulate_drift(ref))
    assert res["drift_share"] > 0.3
    assert res["features"]["utilization_score"]["drifted"]

"""Load configs/params.yaml from the repo root."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def load_params(path: str | Path = ROOT / "configs" / "params.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)

"""Loads the serving bundle (cluster model, ANN, artifacts.json) from MODEL_DIR.

Later: MODEL_SOURCE=mlflow will pull a registered, approved version from the MLflow registry.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import joblib

from src.config import MODEL_DIR


@dataclass
class ModelBundle:
    cluster_model: object
    ann_model: object
    artifacts: dict

    @property
    def version(self) -> str:
        return self.artifacts["model_version"]

    @property
    def profiles(self) -> dict:
        return {int(k): v for k, v in self.artifacts["cluster_profiles"].items()}

    @property
    def recommendations(self) -> dict:
        return {int(k): v for k, v in self.artifacts["recommendations"].items()}


def load_bundle(model_dir: str | Path | None = None) -> ModelBundle:
    d = Path(model_dir or os.getenv("MODEL_DIR", MODEL_DIR))
    return ModelBundle(
        cluster_model=joblib.load(d / "cluster_model.joblib"),
        ann_model=joblib.load(d / "ann_model.joblib"),
        artifacts=json.loads((d / "artifacts.json").read_text()),
    )

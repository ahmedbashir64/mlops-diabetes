"""BentoML serving path (alternative to the Flask API; same model bundle, same features).

Serve locally:   bentoml serve src.serving.bentoml_service:DiabetesRecommender --port 3001
Endpoints:       POST /health, POST /model_info, POST /predict   (BentoML APIs are POST)
Build artifact:  bentoml build -f bentofile.yaml   ->  bentoml containerize diabetes_recommender:latest
"""
import os
import sys
from pathlib import Path

import bentoml
import pandas as pd
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.features.preprocessing import ANN_FEATURES, CLUSTERING_FEATURES, RISK_LABELS, engineer  # noqa: E402
from src.serving.model_loader import load_bundle  # noqa: E402


class Patient(BaseModel):
    age: str = Field(pattern=r"^\[\d{1,2}-\d{2,3}\)$", examples=["[70-80)"])
    gender: str = Field(pattern="^(Male|Female)$")
    time_in_hospital: int = Field(ge=0, le=1000)
    num_procedures: int = Field(ge=0, le=1000)
    num_medications: int = Field(ge=0, le=1000)
    number_outpatient: int = Field(ge=0, le=1000)
    number_emergency: int = Field(ge=0, le=1000)
    number_inpatient: int = Field(ge=0, le=1000)
    number_diagnoses: int = Field(ge=0, le=1000)
    metformin: str = Field(default="No", pattern="^(No|Up|Down|Steady)$")
    insulin: str = Field(default="No", pattern="^(No|Up|Down|Steady)$")


@bentoml.service(name="diabetes_recommender", traffic={"timeout": 30}, resources={"cpu": "1"})
class DiabetesRecommender:
    def __init__(self) -> None:
        self.bundle = load_bundle(os.getenv("MODEL_DIR"))
        self.profiles, self.recs = self.bundle.profiles, self.bundle.recommendations

    @bentoml.api
    def health(self) -> dict:
        return {"status": "healthy", "model_version": self.bundle.version, "serving": "bentoml"}

    @bentoml.api
    def model_info(self) -> dict:
        a = self.bundle.artifacts
        return {"model_name": a["model_name"], "model_version": a["model_version"],
                "mlflow_run_id": a.get("mlflow_run_id"), "metrics": a.get("metrics")}

    @bentoml.api
    def predict(self, patients: list[Patient]) -> dict:
        if not 1 <= len(patients) <= 100:
            raise bentoml.exceptions.InvalidArgument("send between 1 and 100 patients")
        feats = engineer(pd.DataFrame([p.model_dump() for p in patients]))
        clusters = self.bundle.cluster_model.predict(feats[CLUSTERING_FEATURES])
        probs = self.bundle.ann_model.predict_proba(feats[ANN_FEATURES])
        classes = self.bundle.ann_model.classes_
        out = []
        for cid, p in zip(clusters, probs, strict=False):
            cid = int(cid)
            out.append({"cluster_id": cid, "cluster_name": self.profiles[cid]["name"],
                        "readmission_risk": RISK_LABELS[int(classes[p.argmax()])],
                        "risk_probabilities": {RISK_LABELS[int(c)]: round(float(v), 4) for c, v in zip(classes, p, strict=False)},
                        "recommended_medications": self.recs[cid][:5]})
        return {"model_version": self.bundle.version, "predictions": out}

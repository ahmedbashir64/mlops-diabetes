"""KFP v2 pipeline: validate+preprocess -> train -> evaluate (gates) -> register | reject.

Compile:  python pipelines/kubeflow/pipeline_definition.py
          -> pipelines/kubeflow/compiled_pipeline.yaml (submitted by the Airflow DAG)
"""
import sys
from pathlib import Path

from kfp import compiler, dsl

sys.path.insert(0, str(Path(__file__).parent))
from components.components import evaluate, register, reject, train, validate_and_preprocess  # noqa: E402


def _no_cache(task):
    task.set_caching_options(False)
    return task


@dsl.pipeline(name="diabetes-recommendation-training",
              description="Validate data, train clustering + ANN, gate on quality, register challenger")
def training_pipeline(mlflow_tracking_uri: str = "", model_version: str = "kfp"):
    prep = _no_cache(validate_and_preprocess()).set_display_name("A. validate + feature engineering")
    prep.set_retry(num_retries=2)

    trn = _no_cache(train(upstream_rows=prep.output, mlflow_tracking_uri=mlflow_tracking_uri,
                          model_version=model_version)).set_display_name("B. train (clustering + ANN)")

    ev = _no_cache(evaluate(metrics_json=trn.output)).set_display_name("C. evaluate quality gates")

    with dsl.If(ev.output == "true", name="gates-passed"):
        _no_cache(register(metrics_json=trn.output, mlflow_tracking_uri=mlflow_tracking_uri)
                  ).set_display_name("D. register challenger / promote")
    with dsl.Else(name="gates-failed"):
        _no_cache(reject(metrics_json=trn.output)).set_display_name("D. reject candidate")


if __name__ == "__main__":
    out = Path(__file__).parent / "compiled_pipeline.yaml"
    compiler.Compiler().compile(training_pipeline, str(out))
    print(f"Compiled -> {out}")

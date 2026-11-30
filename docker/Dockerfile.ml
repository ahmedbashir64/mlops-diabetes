# Base image for Kubeflow pipeline components (build from repo root):
#   docker build -f docker/Dockerfile.ml -t diabetes-ml:local .
#   kind load docker-image diabetes-ml:local --name mlops
# Local demo image: bakes in the DVC-tracked raw data + Spark GMM export so pods need no DVC creds.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements-ml.txt
COPY configs/ configs/
COPY src/ src/
COPY data/raw/diabetic_data.csv data/raw/diabetic_data.csv
COPY models/spark_clusters.npz models/spark_clustering.json models/
RUN useradd --create-home --uid 10001 ml && chown -R ml /app
USER ml

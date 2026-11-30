"""Feature definitions: schema, transformation logic, ownership and freshness are documented
here and in docs/FEATURE_STORE.md. Transformations live in src/features/preprocessing.py and
are shared by training, serving and this store (no training/serving skew)."""
from pathlib import Path

from feast import FileSource

REPO = Path(__file__).resolve().parent
SOURCE_PATH = str(REPO / "data" / "encounter_features.parquet")

encounter_source = FileSource(
    name="encounter_features_source",
    path=SOURCE_PATH,
    timestamp_field="event_timestamp",
    description="Engineered encounter features exported by feature_store/materialize.py",
)

OWNER = "data-ml-engineering"
TTL_DAYS = 3650   # historical dataset (1999-2008); production freshness target would be 1 day

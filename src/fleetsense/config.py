import os
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", "data/raw"))
DB_PATH = Path(os.getenv("DUCKDB_PATH", "data/warehouse.duckdb"))
FEATURES_PATH = Path(os.getenv("FEATURES_PATH", "data/features/hourly_features.parquet"))
REPORTS_TABLES_DIR = Path(os.getenv("REPORTS_TABLES_DIR", "reports/tables"))
BASE_URL = os.getenv("TLC_BASE_URL", "https://d37ci6vzurychx.cloudfront.net")
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "fleetsense-phase2")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "")
import os
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", "data/raw"))
DB_PATH = Path(os.getenv("DUCKDB_PATH", "data/warehouse.duckdb"))
FEATURES_PATH = Path(os.getenv("FEATURES_PATH", "data/features/hourly_features.parquet"))
BASE_URL = os.getenv("TLC_BASE_URL", "https://d37ci6vzurychx.cloudfront.net")
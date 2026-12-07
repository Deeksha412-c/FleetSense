from pathlib import Path

import duckdb

from fleetsense.config import DB_PATH

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"


def build_models() -> None:
    con = duckdb.connect(str(DB_PATH))
    for f in sorted(SQL_DIR.glob("*.sql")):
        con.execute(f.read_text())
        print(f"ran {f.name}")
    n = con.execute("SELECT count(*) FROM hourly_demand").fetchone()[0]
    print(f"hourly_demand rows: {n}")


if __name__ == "__main__":
    build_models()
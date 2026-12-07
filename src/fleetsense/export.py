from pathlib import Path

import duckdb

from fleetsense.config import DB_PATH

OUT = Path(__file__).resolve().parents[2] / "dashboard" / "data"


def export() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    con.execute(
        "COPY (SELECT CAST(zone_id AS SMALLINT) AS zone_id, pickup_hour, "
        "CAST(trips AS INTEGER) AS trips, "
        "CAST(round(revenue_incl_extras, 2) AS DECIMAL(12,2)) AS revenue_incl_extras, "
        "CAST(round(revenue_base, 2) AS DECIMAL(12,2)) AS revenue_base, "
        "CAST(round(extras_diff, 2) AS DECIMAL(12,2)) AS extras_diff "
        "FROM hourly_demand ORDER BY zone_id, pickup_hour) "
        f"TO '{(OUT / 'hourly_demand.parquet').as_posix()}' "
        "(FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 19)"
    )
    con.execute(
        f"COPY dim_zones TO '{(OUT / 'dim_zones.parquet').as_posix()}' (FORMAT PARQUET)"
    )
    for f in sorted(OUT.glob("*.parquet")):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    export()
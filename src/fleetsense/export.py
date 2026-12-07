from pathlib import Path

import duckdb

from fleetsense.config import DB_PATH

OUT = Path(__file__).resolve().parents[2] / "dashboard" / "data"


def export() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    con.execute(
        "COPY (SELECT zone_id, pickup_hour, trips, revenue_incl_extras, revenue_base, "
        "extras_diff, occupied_vehicle_hours FROM hourly_demand ORDER BY pickup_hour, zone_id) "
        f"TO '{(OUT / 'hourly_demand.parquet').as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    con.execute(
        f"COPY dim_zones TO '{(OUT / 'dim_zones.parquet').as_posix()}' (FORMAT PARQUET)"
    )
    for f in sorted(OUT.glob("*.parquet")):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    export()
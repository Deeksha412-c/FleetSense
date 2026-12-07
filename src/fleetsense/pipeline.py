import argparse
import logging
import re
import time
from datetime import UTC, datetime


import duckdb
import pandera.pandas as pa

from fleetsense.config import DB_PATH
from fleetsense.download import download_month, download_zones

log = logging.getLogger("fleetsense")

REQUIRED = ["VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime",
            "passenger_count", "trip_distance", "PULocationID", "DOLocationID",
            "payment_type", "fare_amount", "tolls_amount", "tip_amount", "total_amount"]
SCHEMA = pa.DataFrameSchema({c: pa.Column(required=True) for c in REQUIRED}, strict=False)

DDL = """
CREATE TABLE IF NOT EXISTS trips_clean (
  source_month VARCHAR, vendor_id INTEGER, pickup_at TIMESTAMP, dropoff_at TIMESTAMP,
  passenger_count INTEGER, trip_distance DOUBLE, pu_zone_id INTEGER, do_zone_id INTEGER,
  payment_type INTEGER, fare_amount DOUBLE, tolls_amount DOUBLE, tip_amount DOUBLE,
  total_amount DOUBLE);
CREATE TABLE IF NOT EXISTS trips_quarantine (
  source_month VARCHAR, vendor_id INTEGER, pickup_at TIMESTAMP, dropoff_at TIMESTAMP,
  passenger_count INTEGER, trip_distance DOUBLE, pu_zone_id INTEGER, do_zone_id INTEGER,
  payment_type INTEGER, fare_amount DOUBLE, tolls_amount DOUBLE, tip_amount DOUBLE,
  total_amount DOUBLE, reason VARCHAR);
CREATE TABLE IF NOT EXISTS run_log (
  run_at TIMESTAMP, source_month VARCHAR, rows_in BIGINT,
  rows_loaded BIGINT, rows_quarantined BIGINT);
"""

STAGE_SQL = """
CREATE OR REPLACE TEMP TABLE staged AS
SELECT *,
  CASE
    WHEN pickup_at IS NULL OR dropoff_at IS NULL THEN 'NULL_TIMESTAMP'
    WHEN dropoff_at <= pickup_at THEN 'DROPOFF_NOT_AFTER_PICKUP'
    WHEN strftime(pickup_at, '%Y-%m') <> ? THEN 'PICKUP_OUTSIDE_MONTH'
    WHEN fare_amount < 0 THEN 'NEGATIVE_FARE'
    WHEN trip_distance < 0 THEN 'NEGATIVE_DISTANCE'
    WHEN pu_zone_id IS NULL OR pu_zone_id NOT IN (SELECT location_id FROM zones)
      OR do_zone_id IS NULL OR do_zone_id NOT IN (SELECT location_id FROM zones)
      THEN 'UNKNOWN_ZONE'
  END AS reason
FROM (
  SELECT CAST(VendorID AS INTEGER) AS vendor_id,
         tpep_pickup_datetime AS pickup_at, tpep_dropoff_datetime AS dropoff_at,
         CAST(passenger_count AS INTEGER) AS passenger_count,
         CAST(trip_distance AS DOUBLE) AS trip_distance,
         CAST(PULocationID AS INTEGER) AS pu_zone_id,
         CAST(DOLocationID AS INTEGER) AS do_zone_id,
         CAST(payment_type AS INTEGER) AS payment_type,
         CAST(fare_amount AS DOUBLE) AS fare_amount,
         CAST(tolls_amount AS DOUBLE) AS tolls_amount,
         CAST(tip_amount AS DOUBLE) AS tip_amount,
         CAST(total_amount AS DOUBLE) AS total_amount
  FROM read_parquet(?)
)
"""


def load_month(con, month: str, parquet_path) -> dict:
    if not re.fullmatch(r"\d{4}-\d{2}", month):
        raise ValueError("month must look like 2025-01")
    path = str(parquet_path)

    # schema check on a small sample
    sample = con.execute("SELECT * FROM read_parquet(?) LIMIT 1000", [path]).df()
    SCHEMA.validate(sample)

    con.execute(DDL)
    con.execute(STAGE_SQL, [month, path])
    rows_in = con.execute("SELECT count(*) FROM staged").fetchone()[0]

    con.execute("BEGIN")
    try:
        con.execute("DELETE FROM trips_clean WHERE source_month = ?", [month])
        con.execute("DELETE FROM trips_quarantine WHERE source_month = ?", [month])
        con.execute("INSERT INTO trips_clean SELECT ?, * EXCLUDE (reason) "
                    "FROM staged WHERE reason IS NULL", [month])
        con.execute("INSERT INTO trips_quarantine SELECT ?, * "
                    "FROM staged WHERE reason IS NOT NULL", [month])
        loaded = con.execute("SELECT count(*) FROM trips_clean WHERE source_month = ?", [month]).fetchone()[0]
        quarantined = con.execute("SELECT count(*) FROM trips_quarantine WHERE source_month = ?", [month]).fetchone()[0]
        assert rows_in == loaded + quarantined, "rows in != loaded + quarantined"
        con.execute("INSERT INTO run_log VALUES (?, ?, ?, ?, ?)",
                    [datetime.now(UTC).replace(tzinfo=None), month, rows_in, loaded, quarantined])
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return {"month": month, "rows_in": rows_in, "loaded": loaded, "quarantined": quarantined}


def months_range(start: str, count: int) -> list[str]:
    y, m = map(int, start.split("-"))
    out = []
    for _ in range(count):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", help="load a single month, e.g. 2025-01")
    ap.add_argument("--start", default="2025-01")
    ap.add_argument("--count", type=int, default=12)
    args = ap.parse_args()
    months = [args.month] if args.month else months_range(args.start, args.count)

    zones_csv = download_zones()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    con.execute("CREATE OR REPLACE TABLE zones AS SELECT LocationID AS location_id, "
                "Borough AS borough, Zone AS zone, service_zone FROM read_csv_auto(?)",
                [str(zones_csv)])

    load_seconds = 0.0
    totals = {"rows_in": 0, "loaded": 0, "quarantined": 0}
    for month in months:
        parquet = download_month(month)  # skipped if already downloaded
        t0 = time.perf_counter()
        r = load_month(con, month, parquet)
        load_seconds += time.perf_counter() - t0
        for k in totals:
            totals[k] += r[k]
        log.info("month=%(month)s rows_in=%(rows_in)d loaded=%(loaded)d quarantined=%(quarantined)d", r)
        print(f"{month} | rows in: {r['rows_in']} | loaded: {r['loaded']} | quarantined: {r['quarantined']}")

    print(f"TOTAL ({len(months)} months) | rows in: {totals['rows_in']} | "
          f"loaded: {totals['loaded']} | quarantined: {totals['quarantined']}")
    print(f"Load + validate time: {load_seconds:.0f}s (NFR-05 limit: 900s)")


if __name__ == "__main__":
    main()
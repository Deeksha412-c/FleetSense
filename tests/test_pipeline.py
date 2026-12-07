import duckdb

from fleetsense.pipeline import load_month


def _make_parquet(path):
    con = duckdb.connect()
    con.execute(f"""
    COPY (SELECT * FROM (VALUES
      (1, TIMESTAMP '2025-01-01 10:00:00', TIMESTAMP '2025-01-01 10:10:00', 1, 2.0, 10, 20, 1, 12.0, 0.0, 2.0, 15.0),
      (1, TIMESTAMP '2025-01-01 11:00:00', TIMESTAMP '2025-01-01 10:50:00', 1, 2.0, 10, 20, 1, 12.0, 0.0, 2.0, 15.0),
      (1, TIMESTAMP '2025-01-02 11:00:00', TIMESTAMP '2025-01-02 11:20:00', 1, 2.0, 10, 20, 1, -5.0, 0.0, 2.0, 15.0),
      (1, TIMESTAMP '2025-01-03 11:00:00', TIMESTAMP '2025-01-03 11:20:00', 1, 2.0, 999, 20, 1, 9.0, 0.0, 1.0, 12.0)
    ) t(VendorID, tpep_pickup_datetime, tpep_dropoff_datetime, passenger_count,
        trip_distance, PULocationID, DOLocationID, payment_type, fare_amount,
        tolls_amount, tip_amount, total_amount)) TO '{path.as_posix()}' (FORMAT PARQUET)""")

def test_load_month_quarantines_and_is_idempotent(tmp_path):
    p = tmp_path / "m.parquet"
    _make_parquet(p)
    con = duckdb.connect()
    con.execute("CREATE TABLE zones AS SELECT * FROM (VALUES (10,'a','b','c'),(20,'a','b','c')) "
                "t(location_id, borough, zone, service_zone)")

    r1 = load_month(con, "2025-01", p)
    assert (r1["rows_in"], r1["loaded"], r1["quarantined"]) == (4, 1, 3)

    r2 = load_month(con, "2025-01", p)  # second run adds no rows
    assert con.execute("SELECT count(*) FROM trips_clean").fetchone()[0] == 1
    assert r2["rows_in"] == r2["loaded"] + r2["quarantined"]
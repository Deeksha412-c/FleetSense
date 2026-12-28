"""Temporal leakage verification suite (NFR-03, AC-2.2).

Proves that:
1. Every production feature function and the full end-to-end feature table
   produce identical features across the 168-hour horizon [t_0 + 1h, t_0 + 168h]
   whether or not trips after forecast origin t_0 exist.
2. Mutating a feature to peek at even one future hour (e.g. lead(trips, 1),
   lag(trips, 167), or a rolling window ending at 167 PRECEDING) causes the
   leakage assertion to FAIL.
"""

from collections.abc import Callable
from datetime import datetime, timedelta

import duckdb
import pytest
from feature_helpers import write_trips_parquet, write_zones_csv

from fleetsense.features import (
    add_calendar_features,
    add_holiday_features,
    add_lag_features,
    add_rolling_features,
    build_feature_table,
)

START = datetime(2025, 1, 1, 0, 0)
N_HOURS = 1100
CUTOFF = START + timedelta(hours=900)  # forecast origin t_0
HORIZON_HOURS = 168


def _make_full_and_truncated_spines(con: duckdb.DuckDBPyConnection) -> None:
    """Create two identical spines except trips after CUTOFF spike in ``spine_full``."""
    for name, truncate in (("spine_full", False), ("spine_trunc", True)):
        con.execute(
            f"CREATE OR REPLACE TABLE {name} (zone_id INTEGER, pickup_hour TIMESTAMP, "
            "trips BIGINT, borough VARCHAR, service_zone VARCHAR, is_airport TINYINT)"
        )
        rows = []
        for i in range(N_HOURS):
            ts = START + timedelta(hours=i)
            base_trips = 1 + (i % 7)
            if ts > CUTOFF:
                trips = 0 if truncate else 500
            else:
                trips = base_trips
            rows.append((10, ts, trips, "Manhattan", "Yellow Zone", 0))
        con.executemany(f"INSERT INTO {name} VALUES (?, ?, ?, ?, ?, ?)", rows)


def assert_no_future_leakage(
    builder: Callable[[duckdb.DuckDBPyConnection, str, str], str],
    horizon_hours: int = HORIZON_HOURS,
) -> None:
    """Fail with AssertionError if any non-target feature in [t_0+1h, t_0+H] reads data > t_0."""
    con = duckdb.connect()
    try:
        _make_full_and_truncated_spines(con)
        out_full = builder(con, "spine_full", "out_full")
        out_trunc = builder(con, "spine_trunc", "out_trunc")

        cols = [
            r[0]
            for r in con.execute(f"DESCRIBE {out_full}").fetchall()
            if r[0] != "trips"
        ]
        sel = ", ".join(cols)
        h_start = CUTOFF + timedelta(hours=1)
        h_end = CUTOFF + timedelta(hours=horizon_hours)
        rows_full = con.execute(
            f"SELECT {sel} FROM {out_full} "
            "WHERE pickup_hour BETWEEN ? AND ? ORDER BY zone_id, pickup_hour",
            [h_start, h_end],
        ).fetchall()
        rows_trunc = con.execute(
            f"SELECT {sel} FROM {out_trunc} "
            "WHERE pickup_hour BETWEEN ? AND ? ORDER BY zone_id, pickup_hour",
            [h_start, h_end],
        ).fetchall()
        assert len(rows_full) == horizon_hours
        assert rows_full == rows_trunc, "Feature leakage detected: output changed after t_0!"
    finally:
        con.close()


def _production_pipeline(con: duckdb.DuckDBPyConnection, src: str, dst: str) -> str:
    add_calendar_features(con, src, f"{dst}_cal")
    add_holiday_features(con, f"{dst}_cal", f"{dst}_hol")
    add_lag_features(con, f"{dst}_hol", f"{dst}_lag")
    add_rolling_features(con, f"{dst}_lag", dst)
    return dst


def test_production_feature_functions_have_no_leakage():
    assert_no_future_leakage(add_calendar_features)
    assert_no_future_leakage(add_holiday_features)
    assert_no_future_leakage(add_lag_features)
    assert_no_future_leakage(_production_pipeline)


def test_leakage_check_fails_on_lead_future_hour():
    def leaky_lead(con: duckdb.DuckDBPyConnection, src: str, dst: str) -> str:
        con.execute(
            f"""
            CREATE OR REPLACE TABLE {dst} AS
            SELECT s.*, lead(s.trips, 1) OVER (PARTITION BY zone_id ORDER BY pickup_hour) AS bad_lead
            FROM {src} s
            """
        )
        return dst

    with pytest.raises(AssertionError, match="Feature leakage detected"):
        assert_no_future_leakage(leaky_lead)


def test_leakage_check_fails_on_lag_167h_boundary_violation():
    def leaky_lag_167(con: duckdb.DuckDBPyConnection, src: str, dst: str) -> str:
        con.execute(
            f"""
            CREATE OR REPLACE TABLE {dst} AS
            SELECT s.*, lag(s.trips, 167) OVER (PARTITION BY zone_id ORDER BY pickup_hour) AS bad_lag
            FROM {src} s
            """
        )
        return dst

    with pytest.raises(AssertionError, match="Feature leakage detected"):
        assert_no_future_leakage(leaky_lag_167)


def test_leakage_check_fails_on_rolling_ending_at_167_preceding():
    def leaky_rolling(con: duckdb.DuckDBPyConnection, src: str, dst: str) -> str:
        con.execute(
            f"""
            CREATE OR REPLACE TABLE {dst} AS
            SELECT
                s.*,
                avg(s.trips) OVER (
                    PARTITION BY zone_id ORDER BY pickup_hour
                    ROWS BETWEEN 191 PRECEDING AND 167 PRECEDING
                ) AS bad_roll
            FROM {src} s
            """
        )
        return dst

    with pytest.raises(AssertionError, match="Feature leakage detected"):
        assert_no_future_leakage(leaky_rolling)


def test_build_feature_table_end_to_end_parquet_duckdb_no_leakage(tmp_path):
    """End-to-end Parquet -> Parquet + DuckDB check with truncation invariance."""
    zones_csv = tmp_path / "zones.csv"
    write_zones_csv(zones_csv, [(10, "Manhattan", "Zone A", "Yellow Zone")])

    full_rows = []
    truncated_rows = []
    for i in range(N_HOURS):
        pickup = START + timedelta(hours=i, minutes=5)
        dropoff = pickup + timedelta(minutes=10)
        n_trips = 1 if i % 7 != 0 else 2
        if pickup >= CUTOFF + timedelta(hours=1):
            n_trips = 20
        for _ in range(n_trips):
            row = (1, pickup, dropoff, 1, 1.5, 10, 10, 1, 10.0, 0.0, 0.0, 10.0)
            full_rows.append(row)
            if pickup < CUTOFF + timedelta(hours=1):
                truncated_rows.append(row)

    full_pq = tmp_path / "full.parquet"
    trunc_pq = tmp_path / "trunc.parquet"
    write_trips_parquet(full_pq, full_rows)
    write_trips_parquet(trunc_pq, truncated_rows)

    full_out = tmp_path / "features_full.parquet"
    trunc_out = tmp_path / "features_trunc.parquet"
    db_path = tmp_path / "warehouse.duckdb"
    end_hour = START + timedelta(hours=N_HOURS - 1)

    summary = build_feature_table(
        [full_pq], zones_csv, out_parquet=full_out, db_path=db_path, start_hour=START, end_hour=end_hour
    )
    build_feature_table(
        [trunc_pq], zones_csv, out_parquet=trunc_out, db_path=None, start_hour=START, end_hour=end_hour
    )

    assert full_out.exists()
    assert summary["feature_rows"] == N_HOURS

    con = duckdb.connect(str(db_path), read_only=True)
    cols = sorted(r[0] for r in con.execute("DESCRIBE feature_table").fetchall() if r[0] != "trips")
    con.close()

    check_con = duckdb.connect()
    sel = ", ".join(cols)
    h_start = CUTOFF + timedelta(hours=1)
    h_end = CUTOFF + timedelta(hours=HORIZON_HOURS)
    full_h = check_con.execute(
        f"SELECT {sel} FROM read_parquet(?) WHERE pickup_hour BETWEEN ? AND ? ORDER BY zone_id, pickup_hour",
        [str(full_out), h_start, h_end],
    ).fetchall()
    trunc_h = check_con.execute(
        f"SELECT {sel} FROM read_parquet(?) WHERE pickup_hour BETWEEN ? AND ? ORDER BY zone_id, pickup_hour",
        [str(trunc_out), h_start, h_end],
    ).fetchall()
    assert len(full_h) == HORIZON_HOURS
    assert full_h == trunc_h

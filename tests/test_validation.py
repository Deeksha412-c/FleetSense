from datetime import datetime

import duckdb
import pytest
from feature_helpers import write_trips_parquet, write_zones_csv

from fleetsense.features import build_feature_table
from fleetsense.validation import DataQualityError, validate_raw_trips


def _mixed_rows():
    return [
        # 8 valid trips so quarantine rate stays controllable in targeted tests
        *[
            (1, datetime(2025, 1, 1, i, 5), datetime(2025, 1, 1, i, 20), 1, 2.0, 10, 20, 1, 10.0, 0.0, 1.0, 11.0)
            for i in range(20)
        ],
        # NULL_TIMESTAMP
        (1, None, datetime(2025, 1, 1, 1, 20), 1, 1.0, 10, 20, 1, 10.0, 0.0, 0.0, 10.0),
        # DROPOFF_NOT_AFTER_PICKUP
        (1, datetime(2025, 1, 1, 2, 20), datetime(2025, 1, 1, 2, 10), 1, 1.0, 10, 20, 1, 10.0, 0.0, 0.0, 10.0),
        # PICKUP_OUTSIDE_MONTH
        (1, datetime(2025, 2, 1, 2, 10), datetime(2025, 2, 1, 2, 20), 1, 1.0, 10, 20, 1, 10.0, 0.0, 0.0, 10.0),
        # NEGATIVE_FARE
        (1, datetime(2025, 1, 1, 3, 10), datetime(2025, 1, 1, 3, 20), 1, 1.0, 10, 20, 1, -5.0, 0.0, 0.0, -5.0),
        # NEGATIVE_DISTANCE
        (1, datetime(2025, 1, 1, 4, 10), datetime(2025, 1, 1, 4, 20), 1, -2.0, 10, 20, 1, 10.0, 0.0, 0.0, 10.0),
        # UNKNOWN_ZONE
        (1, datetime(2025, 1, 1, 5, 10), datetime(2025, 1, 1, 5, 20), 1, 1.0, 999, 20, 1, 10.0, 0.0, 0.0, 10.0),
    ]


def test_validate_quarantines_every_reason_and_logs_counts(tmp_path):
    zones_csv = tmp_path / "zones.csv"
    write_zones_csv(zones_csv, [(10, "Manhattan", "A", "Yellow Zone"), (20, "Queens", "B", "Boro Zone")])
    pq = tmp_path / "yellow_tripdata_2025-01.parquet"
    write_trips_parquet(pq, _mixed_rows())
    db = tmp_path / "warehouse.duckdb"
    summary_csv = tmp_path / "summary.csv"

    res = validate_raw_trips([pq], zones_csv, db_path=db, summary_csv=summary_csv)
    assert res["status"] == "PASSED"
    assert (res["rows_in"], res["rows_out"], res["rows_quarantined"]) == (26, 20, 6)
    assert res["reasons"] == {
        "NULL_TIMESTAMP": 1,
        "DROPOFF_NOT_AFTER_PICKUP": 1,
        "PICKUP_OUTSIDE_MONTH": 1,
        "NEGATIVE_FARE": 1,
        "NEGATIVE_DISTANCE": 1,
        "UNKNOWN_ZONE": 1,
    }
    assert summary_csv.exists()

    # Re-running is idempotent (no duplicate rows in trips_quarantine)
    validate_raw_trips([pq], zones_csv, db_path=db)

    con = duckdb.connect(str(db), read_only=True)
    try:
        q_count = con.execute("SELECT count(*) FROM trips_quarantine").fetchone()[0]
        assert q_count == 6
        q_reasons = {r[0] for r in con.execute("SELECT reason FROM trips_quarantine").fetchall()}
        assert q_reasons == set(res["reasons"])

        logs = con.execute(
            "SELECT step, rows_in, rows_out, rows_quarantined, status FROM validation_run_log"
        ).fetchall()
        assert len(logs) == 2
        assert logs[-1] == ("validate_before_features", 26, 20, 6, "PASSED")
    finally:
        con.close()


def test_validate_stops_pipeline_on_high_quarantine_rate(tmp_path):
    zones_csv = tmp_path / "zones.csv"
    write_zones_csv(zones_csv, [(10, "Manhattan", "A", "Yellow Zone"), (20, "Queens", "B", "Boro Zone")])
    pq = tmp_path / "yellow_tripdata_2025-01.parquet"
    write_trips_parquet(pq, _mixed_rows())
    db = tmp_path / "warehouse.duckdb"
    out_pq = tmp_path / "features.parquet"

    # 6 / 26 = 23.08% > 10% limit -> must halt before features are built
    with pytest.raises(DataQualityError, match="exceeds limit"):
        build_feature_table(
            [pq],
            zones_csv,
            out_parquet=out_pq,
            db_path=db,
            max_quarantine_rate=0.10,
        )

    assert not out_pq.exists()
    con = duckdb.connect(str(db), read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        assert "feature_table" not in tables
        # Quarantine and FAILED run_log entry are still recorded for auditability
        assert con.execute("SELECT count(*) FROM trips_quarantine").fetchone()[0] == 6
        status, rows_in, rows_out, rows_q = con.execute(
            "SELECT status, rows_in, rows_out, rows_quarantined FROM validation_run_log"
        ).fetchone()
        assert (status, rows_in, rows_out, rows_q) == ("FAILED", 26, 20, 6)
    finally:
        con.close()


def test_validate_stops_pipeline_on_missing_schema_column(tmp_path):
    zones_csv = tmp_path / "zones.csv"
    write_zones_csv(zones_csv, [(10, "Manhattan", "A", "Yellow Zone")])
    bad_pq = tmp_path / "bad.parquet"
    con = duckdb.connect()
    con.execute(f"COPY (SELECT 1 AS only_col) TO '{bad_pq.as_posix()}' (FORMAT PARQUET)")
    con.close()
    db = tmp_path / "warehouse.duckdb"

    with pytest.raises(DataQualityError, match="Schema validation failed"):
        validate_raw_trips([bad_pq], zones_csv, db_path=db)

    rcon = duckdb.connect(str(db), read_only=True)
    try:
        status = rcon.execute("SELECT status FROM validation_run_log").fetchone()[0]
        assert status == "FAILED"
    finally:
        rcon.close()


def test_validate_stops_when_all_rows_fail(tmp_path):
    zones_csv = tmp_path / "zones.csv"
    write_zones_csv(zones_csv, [(10, "Manhattan", "A", "Yellow Zone")])
    pq = tmp_path / "yellow_tripdata_2025-01.parquet"
    write_trips_parquet(
        pq,
        [(1, datetime(2025, 1, 1, 1, 0), datetime(2025, 1, 1, 1, 10), 1, 1.0, 999, 10, 1, 10.0, 0.0, 0.0, 10.0)],
    )
    db = tmp_path / "warehouse.duckdb"
    with pytest.raises(DataQualityError, match="All 1 rows failed validation"):
        validate_raw_trips([pq], zones_csv, db_path=db)

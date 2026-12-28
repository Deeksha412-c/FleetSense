from datetime import datetime

import duckdb
import pytest
from feature_helpers import write_trips_parquet, write_zones_csv

from fleetsense.features import build_hourly_spine


def test_build_hourly_spine_filters_invalid_and_zero_fills(tmp_path):
    zones_csv = tmp_path / "zones.csv"
    write_zones_csv(
        zones_csv,
        [
            (10, "Manhattan", "Zone A", "Yellow Zone"),
            (132, "Queens", "JFK Airport", "Airports"),
        ],
    )
    pq = tmp_path / "yellow_tripdata_2025-01.parquet"
    write_trips_parquet(
        pq,
        [
            # Valid trips
            (1, datetime(2025, 1, 1, 0, 5), datetime(2025, 1, 1, 0, 20), 1, 2.0, 10, 132, 1, 10.0, 0.0, 0.0, 10.0),
            (1, datetime(2025, 1, 1, 2, 10), datetime(2025, 1, 1, 2, 25), 1, 1.0, 132, 10, 1, 8.0, 0.0, 0.0, 8.0),
            # Invalid: dropoff <= pickup
            (1, datetime(2025, 1, 1, 1, 10), datetime(2025, 1, 1, 1, 5), 1, 1.0, 10, 132, 1, 8.0, 0.0, 0.0, 8.0),
            # Invalid: outside filename month (2025-01)
            (1, datetime(2025, 2, 1, 0, 5), datetime(2025, 2, 1, 0, 20), 1, 1.0, 10, 132, 1, 8.0, 0.0, 0.0, 8.0),
            # Invalid: negative fare
            (1, datetime(2025, 1, 1, 1, 0), datetime(2025, 1, 1, 1, 10), 1, 1.0, 10, 132, 1, -5.0, 0.0, 0.0, -5.0),
            # Invalid: negative distance
            (1, datetime(2025, 1, 1, 1, 0), datetime(2025, 1, 1, 1, 10), 1, -1.0, 10, 132, 1, 5.0, 0.0, 0.0, 4.0),
            # Invalid: unknown zone
            (1, datetime(2025, 1, 1, 1, 0), datetime(2025, 1, 1, 1, 10), 1, 1.0, 999, 10, 1, 5.0, 0.0, 0.0, 5.0),
        ],
    )
    con = duckdb.connect()
    stats = build_hourly_spine(con, [pq], zones_csv, target_table="spine")
    assert stats == {"rows_in": 7, "rows_valid": 2, "rows_quarantined": 5, "spine_rows": 6}

    rows = con.execute(
        "SELECT zone_id, pickup_hour, trips, is_airport FROM spine ORDER BY zone_id, pickup_hour"
    ).fetchall()
    assert rows == [
        (10, datetime(2025, 1, 1, 0, 0), 1, 0),
        (10, datetime(2025, 1, 1, 1, 0), 0, 0),
        (10, datetime(2025, 1, 1, 2, 0), 0, 0),
        (132, datetime(2025, 1, 1, 0, 0), 0, 1),
        (132, datetime(2025, 1, 1, 1, 0), 0, 1),
        (132, datetime(2025, 1, 1, 2, 0), 1, 1),
    ]


def test_build_hourly_spine_rejects_empty_paths(tmp_path):
    zones_csv = tmp_path / "zones.csv"
    write_zones_csv(zones_csv, [(10, "Manhattan", "Zone A", "Yellow Zone")])
    con = duckdb.connect()
    with pytest.raises(ValueError, match="must not be empty"):
        build_hourly_spine(con, [], zones_csv)

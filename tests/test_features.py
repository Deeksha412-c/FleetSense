import math
from datetime import date, datetime, timedelta

import duckdb
import pytest

from fleetsense.features import (
    add_calendar_features,
    add_holiday_features,
    add_lag_features,
    add_rolling_features,
    build_feature_table,
    build_hourly_spine,
    get_us_dst_dates,
    get_us_public_holidays,
)


def _write_zones_csv(path, zones):
    lines = ["LocationID,Borough,Zone,service_zone"]
    for z_id, borough, zone, sz in zones:
        lines.append(f"{z_id},{borough},{zone},{sz}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_trips_parquet(path, rows):
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE t (
            VendorID INTEGER,
            tpep_pickup_datetime TIMESTAMP,
            tpep_dropoff_datetime TIMESTAMP,
            passenger_count INTEGER,
            trip_distance DOUBLE,
            PULocationID INTEGER,
            DOLocationID INTEGER,
            payment_type INTEGER,
            fare_amount DOUBLE,
            tolls_amount DOUBLE,
            tip_amount DOUBLE,
            total_amount DOUBLE
        )
        """
    )
    con.executemany(
        "INSERT INTO t VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    con.execute(f"COPY t TO '{path.as_posix()}' (FORMAT PARQUET)")
    con.close()


def _make_spine_con(zone_id: int, start: datetime, n_hours: int, trips_fn):
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE spine (zone_id INTEGER, pickup_hour TIMESTAMP, trips BIGINT, "
        "borough VARCHAR, service_zone VARCHAR, is_airport TINYINT)"
    )
    rows = [
        (zone_id, start + timedelta(hours=i), int(trips_fn(i)), "Manhattan", "Yellow Zone", 0)
        for i in range(n_hours)
    ]
    con.executemany("INSERT INTO spine VALUES (?, ?, ?, ?, ?, ?)", rows)
    return con


def test_get_us_dst_dates_2025():
    spring, fall = get_us_dst_dates(2025, 2025)
    assert spring == {date(2025, 3, 9)}
    assert fall == {date(2025, 11, 2)}
    with pytest.raises(ValueError):
        get_us_dst_dates(2026, 2025)


def test_get_us_public_holidays_2025_and_new_year():
    hols = set(get_us_public_holidays(date(2024, 12, 31), date(2026, 1, 2)))
    expected = {
        date(2025, 1, 1),   # New Year's Day
        date(2025, 1, 20),  # MLK Jr. Day
        date(2025, 2, 17),  # Washington's Birthday
        date(2025, 5, 26),  # Memorial Day
        date(2025, 6, 19),  # Juneteenth
        date(2025, 7, 4),   # Independence Day
        date(2025, 9, 1),   # Labor Day
        date(2025, 10, 13), # Columbus Day
        date(2025, 11, 11), # Veterans Day
        date(2025, 11, 27), # Thanksgiving
        date(2025, 12, 25), # Christmas
        date(2026, 1, 1),   # Next year's New Year's Day
    }
    assert expected.issubset(hols)
    with pytest.raises(ValueError):
        get_us_public_holidays(date(2025, 2, 1), date(2025, 1, 1))


def test_build_hourly_spine_filters_invalid_and_zero_fills(tmp_path):
    zones_csv = tmp_path / "zones.csv"
    _write_zones_csv(
        zones_csv,
        [
            (10, "Manhattan", "Zone A", "Yellow Zone"),
            (132, "Queens", "JFK Airport", "Airports"),
        ],
    )
    pq = tmp_path / "yellow_tripdata_2025-01.parquet"
    _write_trips_parquet(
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
            # Invalid: unknown zone
            (1, datetime(2025, 1, 1, 1, 0), datetime(2025, 1, 1, 1, 10), 1, 1.0, 999, 10, 1, 5.0, 0.0, 0.0, 5.0),
        ],
    )
    con = duckdb.connect()
    stats = build_hourly_spine(con, [pq], zones_csv, target_table="spine")
    assert stats == {"rows_in": 6, "rows_valid": 2, "rows_quarantined": 4, "spine_rows": 6}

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


def test_add_calendar_features():
    con = duckdb.connect()
    con.execute("CREATE TABLE s (zone_id INTEGER, pickup_hour TIMESTAMP, trips BIGINT)")
    con.executemany(
        "INSERT INTO s VALUES (?, ?, ?)",
        [
            (10, datetime(2025, 3, 9, 6, 0), 5),   # Sunday, DST spring forward
            (10, datetime(2025, 11, 2, 18, 0), 8), # Sunday, DST fall back
            (10, datetime(2025, 11, 3, 0, 0), 2),  # Monday
        ],
    )
    add_calendar_features(con, "s", "out")
    rows = {
        r[0]: r[1:]
        for r in con.execute(
            "SELECT pickup_hour, hour, dayofweek, is_weekend, day_of_month, month, "
            "hour_sin, hour_cos, dow_sin, dow_cos, is_dst_spring_forward, is_dst_fall_back "
            "FROM out"
        ).fetchall()
    }
    sun_sf = rows[datetime(2025, 3, 9, 6, 0)]
    assert sun_sf[:5] == (6, 6, 1, 9, 3)
    assert sun_sf[5] == pytest.approx(math.sin(2 * math.pi * 6 / 24), abs=1e-6)
    assert sun_sf[6] == pytest.approx(math.cos(2 * math.pi * 6 / 24), abs=1e-6)
    assert sun_sf[9:] == (1, 0)

    sun_fb = rows[datetime(2025, 11, 2, 18, 0)]
    assert sun_fb[9:] == (0, 1)

    mon = rows[datetime(2025, 11, 3, 0, 0)]
    assert mon[:3] == (0, 0, 0)
    assert mon[7] == pytest.approx(0.0, abs=1e-6)
    assert mon[8] == pytest.approx(1.0, abs=1e-6)
    assert mon[9:] == (0, 0)


def test_add_holiday_features_including_eve_after_and_lag():
    con = duckdb.connect()
    con.execute("CREATE TABLE s (zone_id INTEGER, pickup_hour TIMESTAMP, trips BIGINT)")
    con.executemany(
        "INSERT INTO s VALUES (?, ?, ?)",
        [
            (10, datetime(2025, 12, 24, 12, 0), 1), # Christmas Eve
            (10, datetime(2025, 12, 25, 12, 0), 1), # Christmas Day
            (10, datetime(2025, 12, 26, 12, 0), 1), # Day after Christmas
            (10, datetime(2025, 12, 31, 12, 0), 1), # New Year's Eve (2026-01-01 is holiday)
            (10, datetime(2026, 1, 1, 12, 0), 1),   # New Year's Day; t-168h is Christmas Day!
        ],
    )
    add_holiday_features(con, "s", "out")
    rows = {
        r[0]: r[1:]
        for r in con.execute(
            "SELECT pickup_hour, is_holiday, is_holiday_eve, is_day_after_holiday, "
            "lag_168h_is_holiday FROM out"
        ).fetchall()
    }
    assert rows[datetime(2025, 12, 24, 12, 0)] == (0, 1, 0, 0)
    assert rows[datetime(2025, 12, 25, 12, 0)] == (1, 0, 0, 0)
    assert rows[datetime(2025, 12, 26, 12, 0)] == (0, 0, 1, 0)
    assert rows[datetime(2025, 12, 31, 12, 0)] == (0, 1, 0, 0)
    assert rows[datetime(2026, 1, 1, 12, 0)] == (1, 0, 0, 1)


def test_add_lag_features_exact_offsets_and_warmup():
    start = datetime(2025, 1, 1, 0, 0)
    con = _make_spine_con(10, start, 700, lambda i: i)
    add_lag_features(con, "spine", "out")

    r_early = con.execute(
        "SELECT lag_168h, lag_336h, lag_504h, lag_672h FROM out WHERE pickup_hour = ?",
        [start + timedelta(hours=167)],
    ).fetchone()
    assert r_early == (None, None, None, None)

    r_672 = con.execute(
        "SELECT lag_168h, lag_336h, lag_504h, lag_672h FROM out WHERE pickup_hour = ?",
        [start + timedelta(hours=672)],
    ).fetchone()
    assert r_672 == (504.0, 336.0, 168.0, 0.0)


def test_add_rolling_features_exact_math_and_warmup():
    start = datetime(2025, 1, 1, 0, 0)
    # Linear ramp trips = i so rolling averages have closed-form expectations
    con = _make_spine_con(10, start, 850, lambda i: i)
    add_lag_features(con, "spine", "lagged")
    add_rolling_features(con, "lagged", "out")

    # Hour 838 lacks 672 complete observations in [t-839, t-168]
    r_838 = con.execute(
        "SELECT rolling_mean_672h_lag168, trend_ratio_1w_vs_4w FROM out WHERE pickup_hour = ?",
        [start + timedelta(hours=838)],
    ).fetchone()
    assert r_838 == (None, None)

    # Hour 839 has exact window [0, 671] for w672, [504, 671] for w168, [648, 671] for w24
    r_839 = con.execute(
        """
        SELECT
            same_hod_dow_mean_4w,
            same_hod_dow_median_4w,
            same_hod_dow_std_4w,
            rolling_mean_24h_lag168,
            rolling_mean_168h_lag168,
            rolling_max_168h_lag168,
            rolling_mean_672h_lag168,
            trend_ratio_1w_vs_4w
        FROM out WHERE pickup_hour = ?
        """,
        [start + timedelta(hours=839)],
    ).fetchone()

    lags = [839 - 168, 839 - 336, 839 - 504, 839 - 672]  # [671, 503, 335, 167]
    expected_mean_4w = sum(lags) / 4.0
    expected_median_4w = (lags[1] + lags[2]) / 2.0
    expected_std_4w = math.sqrt(sum((x - expected_mean_4w) ** 2 for x in lags) / 3.0)
    expected_w24 = (648 + 671) / 2.0
    expected_w168 = (504 + 671) / 2.0
    expected_w672 = (0 + 671) / 2.0
    expected_trend = (expected_w168 + 1.0) / (expected_w672 + 1.0)

    assert r_839[0] == pytest.approx(expected_mean_4w, rel=1e-5)
    assert r_839[1] == pytest.approx(expected_median_4w, rel=1e-5)
    assert r_839[2] == pytest.approx(expected_std_4w, rel=1e-5)
    assert r_839[3] == pytest.approx(expected_w24, rel=1e-5)
    assert r_839[4] == pytest.approx(expected_w168, rel=1e-5)
    assert r_839[5] == pytest.approx(671.0, rel=1e-5)
    assert r_839[6] == pytest.approx(expected_w672, rel=1e-5)
    assert r_839[7] == pytest.approx(expected_trend, rel=1e-5)


def test_build_feature_table_end_to_end_and_no_leakage(tmp_path):
    """Verify Parquet + DuckDB output AND truncation invariance across a 168h horizon."""
    zones_csv = tmp_path / "zones.csv"
    _write_zones_csv(zones_csv, [(10, "Manhattan", "Zone A", "Yellow Zone")])

    start = datetime(2025, 1, 1, 0, 0)
    n_hours = 1100  # ~45.8 days
    cutoff = start + timedelta(hours=900)  # forecast origin t_0

    full_rows = []
    truncated_rows = []
    for i in range(n_hours):
        pickup = start + timedelta(hours=i, minutes=5)
        dropoff = pickup + timedelta(minutes=10)
        # Dramatically spike trips after cutoff so any future leakage stands out immediately
        n_trips = 1 if i % 7 != 0 else 2
        if pickup >= cutoff + timedelta(hours=1):
            n_trips = 20
        for _ in range(n_trips):
            row = (1, pickup, dropoff, 1, 1.5, 10, 10, 1, 10.0, 0.0, 0.0, 10.0)
            full_rows.append(row)
            if pickup < cutoff + timedelta(hours=1):
                truncated_rows.append(row)

    full_pq = tmp_path / "full.parquet"
    trunc_pq = tmp_path / "trunc.parquet"
    _write_trips_parquet(full_pq, full_rows)
    _write_trips_parquet(trunc_pq, truncated_rows)

    full_out = tmp_path / "features_full.parquet"
    trunc_out = tmp_path / "features_trunc.parquet"
    db_path = tmp_path / "warehouse.duckdb"

    end_hour = start + timedelta(hours=n_hours - 1)
    summary_full = build_feature_table(
        [full_pq], zones_csv, out_parquet=full_out, db_path=db_path, start_hour=start, end_hour=end_hour
    )
    build_feature_table(
        [trunc_pq], zones_csv, out_parquet=trunc_out, db_path=None, start_hour=start, end_hour=end_hour
    )

    assert full_out.exists()
    assert summary_full["feature_rows"] == n_hours

    con = duckdb.connect(str(db_path), read_only=True)
    cols = {r[0] for r in con.execute("DESCRIBE feature_table").fetchall()}
    required_cols = {
        "zone_id",
        "pickup_hour",
        "trips",
        "hour",
        "dayofweek",
        "is_weekend",
        "is_holiday",
        "is_holiday_eve",
        "is_day_after_holiday",
        "lag_168h_is_holiday",
        "lag_168h",
        "lag_336h",
        "lag_504h",
        "lag_672h",
        "same_hod_dow_mean_4w",
        "same_hod_dow_median_4w",
        "same_hod_dow_std_4w",
        "rolling_mean_24h_lag168",
        "rolling_mean_168h_lag168",
        "rolling_std_168h_lag168",
        "rolling_max_168h_lag168",
        "rolling_mean_672h_lag168",
        "trend_ratio_1w_vs_4w",
    }
    assert required_cols.issubset(cols)
    con.close()

    # Truncation-invariance check over the entire 168-hour horizon [t_0 + 1h, t_0 + 168h]
    feature_cols = sorted(required_cols - {"trips"})
    sel = ", ".join(feature_cols)
    check_con = duckdb.connect()
    h_start = cutoff + timedelta(hours=1)
    h_end = cutoff + timedelta(hours=168)
    full_h = check_con.execute(
        f"SELECT {sel} FROM read_parquet(?) WHERE pickup_hour BETWEEN ? AND ? ORDER BY zone_id, pickup_hour",
        [str(full_out), h_start, h_end],
    ).fetchall()
    trunc_h = check_con.execute(
        f"SELECT {sel} FROM read_parquet(?) WHERE pickup_hour BETWEEN ? AND ? ORDER BY zone_id, pickup_hour",
        [str(trunc_out), h_start, h_end],
    ).fetchall()
    assert len(full_h) == 168
    assert full_h == trunc_h

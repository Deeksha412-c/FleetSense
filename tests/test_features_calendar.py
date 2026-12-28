import math
from datetime import date, datetime

import duckdb
import pytest

from fleetsense.features import add_calendar_features, get_us_dst_dates


def test_get_us_dst_dates_2025():
    spring, fall = get_us_dst_dates(2025, 2025)
    assert spring == {date(2025, 3, 9)}
    assert fall == {date(2025, 11, 2)}
    with pytest.raises(ValueError):
        get_us_dst_dates(2026, 2025)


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
            "SELECT pickup_hour, hour, dayofweek, is_weekend, day_of_month, month, week_of_year, "
            "hour_sin, hour_cos, dow_sin, dow_cos, is_dst_spring_forward, is_dst_fall_back "
            "FROM out"
        ).fetchall()
    }
    sun_sf = rows[datetime(2025, 3, 9, 6, 0)]
    assert sun_sf[:6] == (6, 6, 1, 9, 3, 10)
    assert sun_sf[6] == pytest.approx(math.sin(2 * math.pi * 6 / 24), abs=1e-6)
    assert sun_sf[7] == pytest.approx(math.cos(2 * math.pi * 6 / 24), abs=1e-6)
    assert sun_sf[10:] == (1, 0)

    sun_fb = rows[datetime(2025, 11, 2, 18, 0)]
    assert sun_fb[10:] == (0, 1)

    mon = rows[datetime(2025, 11, 3, 0, 0)]
    assert mon[:3] == (0, 0, 0)
    assert mon[8] == pytest.approx(0.0, abs=1e-6)
    assert mon[9] == pytest.approx(1.0, abs=1e-6)
    assert mon[10:] == (0, 0)


def test_add_calendar_features_rejects_empty_table():
    con = duckdb.connect()
    con.execute("CREATE TABLE s (zone_id INTEGER, pickup_hour TIMESTAMP, trips BIGINT)")
    with pytest.raises(ValueError, match="empty"):
        add_calendar_features(con, "s", "out")

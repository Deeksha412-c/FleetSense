from datetime import date, datetime

import duckdb
import pytest

from fleetsense.features import add_holiday_features, get_us_public_holidays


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
            (10, datetime(2026, 1, 1, 12, 0), 1),   # New Year's Day; t-168h is Christmas Day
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


def test_add_holiday_features_rejects_empty_table():
    con = duckdb.connect()
    con.execute("CREATE TABLE s (zone_id INTEGER, pickup_hour TIMESTAMP, trips BIGINT)")
    with pytest.raises(ValueError, match="empty"):
        add_holiday_features(con, "s", "out")

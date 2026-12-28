from datetime import datetime, timedelta

from feature_helpers import make_spine_con

from fleetsense.features import add_lag_features


def test_three_hour_lag_uses_only_earlier_hours():
    """Minimal 3-hour check: third hour's lags never read current or future values."""
    start = datetime(2025, 1, 1, 0, 0)
    values = [10, 20, 999]
    con = make_spine_con(10, start, 3, lambda i: values[i])
    add_lag_features(con, "spine", "out")

    hour_3 = con.execute(
        "SELECT lag_168h, lag_336h, lag_504h, lag_672h FROM out WHERE pickup_hour = ?",
        [start + timedelta(hours=2)],
    ).fetchone()
    # With only 3 hours of history, every >=168h lag must be NULL (never 999)
    assert hour_3 == (None, None, None, None)


def test_add_lag_features_exact_offsets_and_isolation_by_zone():
    start = datetime(2025, 1, 1, 0, 0)
    con = make_spine_con(10, start, 700, lambda i: i)
    # Add a second zone with very different counts to confirm PARTITION BY zone_id
    other_rows = [
        (20, start + timedelta(hours=i), 10_000 + i, "Queens", "Boro Zone", 0)
        for i in range(700)
    ]
    con.executemany("INSERT INTO spine VALUES (?, ?, ?, ?, ?, ?)", other_rows)

    add_lag_features(con, "spine", "out")

    r_early = con.execute(
        "SELECT lag_168h, lag_336h, lag_504h, lag_672h FROM out "
        "WHERE zone_id = 10 AND pickup_hour = ?",
        [start + timedelta(hours=167)],
    ).fetchone()
    assert r_early == (None, None, None, None)

    r_672_z10 = con.execute(
        "SELECT lag_168h, lag_336h, lag_504h, lag_672h FROM out "
        "WHERE zone_id = 10 AND pickup_hour = ?",
        [start + timedelta(hours=672)],
    ).fetchone()
    assert r_672_z10 == (504.0, 336.0, 168.0, 0.0)

    r_672_z20 = con.execute(
        "SELECT lag_168h, lag_336h, lag_504h, lag_672h FROM out "
        "WHERE zone_id = 20 AND pickup_hour = ?",
        [start + timedelta(hours=672)],
    ).fetchone()
    assert r_672_z20 == (10_504.0, 10_336.0, 10_168.0, 10_000.0)

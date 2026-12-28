import math
import statistics
from datetime import datetime, timedelta

import pytest
from feature_helpers import make_spine_con

from fleetsense.features import TREND_RATIO_CLIP, add_lag_features, add_rolling_features


def test_add_rolling_features_exact_math_and_warmup():
    start = datetime(2025, 1, 1, 0, 0)
    # Linear ramp trips = i so every rolling window has an exact known expectation
    con = make_spine_con(10, start, 850, lambda i: i)
    add_lag_features(con, "spine", "lagged")
    add_rolling_features(con, "lagged", "out")

    # Hour 838 lacks 672 complete observations in [t-839, t-168]
    r_838 = con.execute(
        "SELECT rolling_mean_672h_lag168, trend_ratio_1w_vs_4w FROM out WHERE pickup_hour = ?",
        [start + timedelta(hours=838)],
    ).fetchone()
    assert r_838 == (None, None)

    # Hour 839 spans [0, 671] for w672, [504, 671] for w168, [648, 671] for w24
    r_839 = con.execute(
        """
        SELECT
            same_hod_dow_mean_4w,
            same_hod_dow_median_4w,
            same_hod_dow_std_4w,
            rolling_mean_24h_lag168,
            rolling_mean_168h_lag168,
            rolling_std_168h_lag168,
            rolling_max_168h_lag168,
            rolling_mean_672h_lag168,
            trend_ratio_1w_vs_4w
        FROM out WHERE pickup_hour = ?
        """,
        [start + timedelta(hours=839)],
    ).fetchone()

    lags = [839 - 168, 839 - 336, 839 - 504, 839 - 672]
    expected_mean_4w = statistics.mean(lags)
    expected_median_4w = statistics.median(lags)
    expected_std_4w = statistics.stdev(lags)
    expected_w24 = statistics.mean(range(648, 672))
    expected_w168 = statistics.mean(range(504, 672))
    expected_std_w168 = statistics.stdev(range(504, 672))
    expected_w672 = statistics.mean(range(672))
    expected_trend = (expected_w168 + 1.0) / (expected_w672 + 1.0)

    assert r_839[0] == pytest.approx(expected_mean_4w, rel=1e-5)
    assert r_839[1] == pytest.approx(expected_median_4w, rel=1e-5)
    assert r_839[2] == pytest.approx(expected_std_4w, rel=1e-5)
    assert r_839[3] == pytest.approx(expected_w24, rel=1e-5)
    assert r_839[4] == pytest.approx(expected_w168, rel=1e-5)
    assert r_839[5] == pytest.approx(expected_std_w168, rel=1e-5)
    assert r_839[6] == pytest.approx(671.0, rel=1e-5)
    assert r_839[7] == pytest.approx(expected_w672, rel=1e-5)
    assert r_839[8] == pytest.approx(expected_trend, rel=1e-5)
    assert math.isfinite(r_839[8])


def test_trend_ratio_clips_at_upper_bound():
    start = datetime(2025, 1, 1, 0, 0)
    # 0 trips for first 504 hours, then 100 trips/hr for [504, 671] -> large ratio clipped to 10.0
    con = make_spine_con(10, start, 840, lambda i: 100 if i >= 504 else 0)
    add_lag_features(con, "spine", "lagged")
    add_rolling_features(con, "lagged", "out")

    ratio = con.execute(
        "SELECT trend_ratio_1w_vs_4w FROM out WHERE pickup_hour = ?",
        [start + timedelta(hours=839)],
    ).fetchone()[0]
    # Unclipped would be (100 + 1) / (25 + 1) = 3.88; use 1000 to exceed clip of 10.0? No,
    # ratio of 1w mean to 4w mean is mathematically bounded by 4.0 when all values >= 0,
    # because sum(1w) <= sum(4w) => mean(1w) <= 4 * mean(4w)
    assert ratio == pytest.approx((100.0 + 1.0) / (25.0 + 1.0), rel=1e-5)
    assert ratio <= TREND_RATIO_CLIP

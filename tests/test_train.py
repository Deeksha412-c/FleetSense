from datetime import datetime, timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest

from fleetsense.features import (
    add_calendar_features,
    add_holiday_features,
    add_lag_features,
    add_rolling_features,
)
from fleetsense.splits import Fold
from fleetsense.train import (
    FEATURE_COLS,
    build_comparison_tables,
    compute_metrics,
    forecast_zone_stl_arima,
    prepare_fold_data,
    train_predict_lgbm,
)


def _build_synthetic_features_parquet(tmp_path, n_hours: int = 1200):
    start = datetime(2025, 1, 1, 0, 0)
    con = duckdb.connect()
    try:
        con.execute(
            "CREATE TABLE spine (zone_id INTEGER, pickup_hour TIMESTAMP, trips BIGINT, "
            "borough VARCHAR, service_zone VARCHAR, is_airport TINYINT)"
        )
        rows = []
        for zid, base in ((10, 20), (20, 5)):
            for i in range(n_hours):
                ts = start + timedelta(hours=i)
                trips = base + (i % 24) + (2 if (i // 24) % 7 < 5 else 0)
                rows.append((zid, ts, trips, "Manhattan", "Yellow Zone", 0))
        con.executemany("INSERT INTO spine VALUES (?, ?, ?, ?, ?, ?)", rows)
        add_calendar_features(con, "spine", "c")
        add_holiday_features(con, "c", "h")
        add_lag_features(con, "h", "l")
        add_rolling_features(con, "l", "r")
        pq = tmp_path / "features.parquet"
        con.execute(f"COPY r TO '{pq.as_posix()}' (FORMAT PARQUET)")
        return pq, start
    finally:
        con.close()


def test_prepare_fold_data_and_lgbm_predict_without_error(tmp_path):
    pq, start = _build_synthetic_features_parquet(tmp_path)
    fold = Fold(
        fold_id="fold_1",
        train_start=start + timedelta(hours=840),
        origin=start + timedelta(hours=1000),
        eval_start=start + timedelta(hours=1001),
        eval_end=start + timedelta(hours=1168),
    )
    x_train, y_train, x_eval, meta_eval = prepare_fold_data(pq, fold)
    assert list(x_train.columns) == list(FEATURE_COLS)
    assert "trips" not in x_train.columns
    assert "pickup_hour" not in x_train.columns
    assert len(x_eval) == 2 * 168
    assert (pd.to_datetime(meta_eval["pickup_hour"]) > fold.origin).all()

    _, preds = train_predict_lgbm(
        x_train,
        y_train,
        x_eval,
        objective="regression_l1",
        seed=42,
        params={"n_estimators": 20, "num_leaves": 15, "min_child_samples": 10},
    )
    assert preds.shape == (len(x_eval),)
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= 0.0)


def test_forecast_zone_stl_arima_active_and_zero_series():
    start = pd.Timestamp("2025-01-01 00:00:00")
    t = np.arange(4 * 24)
    active = 10.0 + 4.0 * np.sin(2.0 * np.pi * t / 24.0)
    fc, phi, fallback = forecast_zone_stl_arima(active, start, horizon=24, period=24)
    assert fc.shape == (24,)
    assert np.all(np.isfinite(fc))
    assert np.all(fc >= 0.0)
    assert not fallback
    assert phi is not None

    zeros = np.zeros(4 * 24)
    fc_z, phi_z, fb_z = forecast_zone_stl_arima(zeros, start, horizon=24, period=24)
    assert np.all(fc_z == 0.0)
    assert phi_z == 0.0
    assert not fb_z


def test_compute_metrics_and_comparison_tables():
    actual = np.array([10.0, 20.0, 30.0])
    sn = np.array([12.0, 16.0, 36.0])  # errors: 2, 4, 6 -> MAE = 4.0
    model = np.array([11.0, 19.0, 30.0])  # errors: 1, 1, 0 -> MAE = 2/3
    m = compute_metrics(actual, model, sn)
    assert m["mae"] == pytest.approx(2.0 / 3.0)
    assert m["sn_mae"] == pytest.approx(4.0)
    assert m["mae_skill_vs_sn"] == pytest.approx(1.0 - (2.0 / 3.0) / 4.0)

    df = pd.DataFrame(
        {
            "fold_id": ["fold_1", "fold_1", "fold_2", "fold_2"],
            "zone_id": [10, 20, 10, 20],
            "zone_tier": ["high", "low", "high", "low"],
            "hour_band": ["am_peak", "night", "am_peak", "night"],
            "actual_trips": [10.0, 5.0, 12.0, 6.0],
            "baseline_pred": [14.0, 7.0, 15.0, 8.0],
            "pred_lgbm_l1": [11.0, 5.0, 12.0, 6.0],
            "pred_statsmodels_stl_arima": [12.0, 6.0, 13.0, 7.0],
        }
    )
    folds_df, summary_df, seg_df = build_comparison_tables(
        df,
        {
            "seasonal_naive_168h": "baseline_pred",
            "lgbm_l1": "pred_lgbm_l1",
            "statsmodels_stl_arima": "pred_statsmodels_stl_arima",
        },
    )
    assert len(folds_df) == 6
    assert set(summary_df["model_name"]) == {
        "seasonal_naive_168h",
        "lgbm_l1",
        "statsmodels_stl_arima",
    }
    assert bool(summary_df.loc[summary_df["model_name"] == "lgbm_l1", "beats_sn"].iloc[0])
    assert not seg_df.empty

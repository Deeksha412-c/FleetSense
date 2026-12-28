from datetime import datetime, timedelta

import duckdb
import lightgbm as lgb
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fleetsense.api import create_app
from fleetsense.features import (
    add_calendar_features,
    add_holiday_features,
    add_lag_features,
    add_rolling_features,
)
from fleetsense.serving import build_serving_bundle
from fleetsense.splits import Fold
from fleetsense.train import prepare_fold_data


def _create_mini_serving_bundle(tmp_path):
    start = datetime(2025, 1, 1, 0, 0)
    n_hours = 2400  # 100 days
    con = duckdb.connect()
    try:
        con.execute(
            "CREATE TABLE spine (zone_id INTEGER, pickup_hour TIMESTAMP, trips BIGINT, "
            "borough VARCHAR, service_zone VARCHAR, is_airport TINYINT)"
        )
        rows = []
        for zid, base, borough in ((10, 20, "Manhattan"), (20, 15, "Manhattan"), (30, 5, "Queens")):
            for i in range(n_hours):
                ts = start + timedelta(hours=i)
                rows.append((zid, ts, base + (i % 12), borough, "Yellow Zone", 0))
        con.executemany("INSERT INTO spine VALUES (?, ?, ?, ?, ?, ?)", rows)
        add_calendar_features(con, "spine", "c")
        add_holiday_features(con, "c", "h")
        add_lag_features(con, "h", "l")
        add_rolling_features(con, "l", "r")
        feat_pq = tmp_path / "features.parquet"
        con.execute(f"COPY r TO '{feat_pq.as_posix()}' (FORMAT PARQUET)")
    finally:
        con.close()

    trained_through = start + timedelta(hours=1800)
    fold = Fold(
        "f1",
        start + timedelta(hours=840),
        trained_through,
        trained_through + timedelta(hours=1),
        trained_through + timedelta(hours=168),
    )
    x_train, y_train, _, _ = prepare_fold_data(feat_pq, fold)
    model = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=10,
        num_leaves=7,
        min_child_samples=5,
        random_state=42,
        verbose=-1,
    )
    model.fit(x_train, y_train, categorical_feature=["zone_id", "borough", "service_zone", "zone_tier"])
    model_path = tmp_path / "model.txt"
    model.booster_.save_model(str(model_path))

    map_csv = tmp_path / "zone_districts.csv"
    pd.DataFrame(
        {
            "zone_id": [10, 20, 30],
            "borough": ["Manhattan", "Manhattan", "Queens"],
            "zone": ["Zone 10", "Zone 20", "Zone 30"],
            "service_zone": ["Yellow Zone", "Yellow Zone", "Boro Zone"],
            "district_id": ["manhattan_midtown", "manhattan_midtown", "queens"],
            "district_name": ["Midtown Manhattan", "Midtown Manhattan", "Queens"],
            "district_group": ["Manhattan", "Manhattan", "Queens"],
        }
    ).to_csv(map_csv, index=False)

    sdir = build_serving_bundle(
        features_parquet=feat_pq,
        model_path=model_path,
        serving_dir=tmp_path / "serving",
        trained_through=trained_through,
        history_days=45,
        mlflow_run_id="test-run-id",
        model_name="lgbm_l1",
    )
    # Write a minimal shift interval calibration file so /shifts endpoints are exercised
    (sdir / "shift_intervals.json").write_text(
        """{
            "model_name": "lgbm_l1",
            "interval_level": 0.80,
            "calibration_method": "split_conformal_signed_residuals",
            "calibration_folds": ["fold_1"],
            "backtest_zone_coverage_pct": 80.5,
            "backtest_district_coverage_pct": 79.2,
            "zone_calibrator": {
                "global": [-5.0, 7.0],
                "by_shift": {},
                "by_group": {},
                "by_group_shift": {}
            },
            "district_calibrator": {
                "global": [-10.0, 12.0],
                "by_shift": {},
                "by_group": {},
                "by_group_shift": {}
            }
        }""",
        encoding="utf-8",
    )
    return sdir, map_csv


def test_api_returns_both_zone_and_district_views_and_reconciles(tmp_path):
    sdir, map_csv = _create_mini_serving_bundle(tmp_path)
    app = create_app(serving_dir=str(sdir), district_map_path=str(map_csv))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        v = client.get("/version")
        assert v.status_code == 200
        assert v.json()["mlflow_run_id"] == "test-run-id"
        assert v.json()["n_districts"] == 2
        assert v.json()["n_zones"] == 3

        assert client.get("/districts").json()["count"] == 2
        assert client.get("/zones").json()["count"] == 3

        # Zone endpoint returns zone hourly + rolled-up district view
        zr = client.get("/forecasts/10?horizon_hours=24")
        assert zr.status_code == 200
        zdata = zr.json()
        assert zdata["district_id"] == "manhattan_midtown"
        assert len(zdata["hourly"]) == 24
        assert len(zdata["district_view"]["hourly"]) == 24

        # District endpoint returns rolled-up district hourly + constituent zones
        dr = client.get("/forecasts/districts/manhattan_midtown?horizon_hours=24&include_zones=true")
        assert dr.status_code == 200
        ddata = dr.json()
        assert ddata["n_zones"] == 2
        assert len(ddata["district_hourly"]) == 24
        assert len(ddata["zones"]) == 2

        # Exact reconciliation: district hour == sum of zone 10 + zone 20
        for h in range(24):
            sum_zones = sum(z["hourly"][h]["predicted_trips"] for z in ddata["zones"])
            assert ddata["district_hourly"][h]["predicted_trips"] == pytest.approx(sum_zones, abs=0.05)

        # Input validation
        assert client.get("/forecasts/999").status_code == 404
        assert client.get("/forecasts/districts/unknown_dist").status_code == 404
        assert client.get("/forecasts/abc").status_code == 422
        assert client.get("/forecasts/10?horizon_hours=0").status_code == 422
        assert client.get("/forecasts/10?horizon_hours=169").status_code == 422
        # CR-2 shift endpoints (zone + district)
        zs = client.get("/forecasts/10/shifts?horizon_shifts=6")
        assert zs.status_code == 200
        zs_data = zs.json()
        assert len(zs_data["shifts"]) == 6
        assert zs_data["prediction_interval"]["level"] == 0.8
        for sh in zs_data["shifts"]:
            assert 0.0 <= sh["interval_lower"] <= sh["interval_upper"]

        ds = client.get("/forecasts/districts/manhattan_midtown/shifts?horizon_shifts=6")
        assert ds.status_code == 200
        ds_data = ds.json()
        assert len(ds_data["shifts"]) == 6
        assert ds_data["n_zones"] == 2
        for sh in ds_data["shifts"]:
            assert 0.0 <= sh["interval_lower"] <= sh["interval_upper"]

        assert client.get("/forecasts/999/shifts").status_code == 404
        assert client.get("/forecasts/10/shifts?horizon_shifts=0").status_code == 422
        assert client.get("/forecasts/10/shifts?horizon_shifts=43").status_code == 422

        # OpenAPI schema lists both shift endpoints
        oa = client.get("/openapi.json")
        assert oa.status_code == 200
        paths = oa.json()["paths"]
        assert "/forecasts/{zone_id}/shifts" in paths
        assert "/forecasts/districts/{district_id}/shifts" in paths


def test_api_returns_503_when_model_bundle_missing(tmp_path):
    app = create_app(serving_dir=str(tmp_path / "missing"), district_map_path=str(tmp_path / "m.csv"))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        assert client.get("/forecasts/10").status_code == 503

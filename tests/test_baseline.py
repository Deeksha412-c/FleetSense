from datetime import datetime, timedelta

import duckdb
import mlflow
import pytest
from feature_helpers import make_spine_con
from mlflow.tracking import MlflowClient

from fleetsense.baseline import (
    add_seasonal_naive_prediction,
    count_first_week_non_null,
    evaluate_seasonal_naive,
    log_baseline_to_mlflow,
    score_predictions,
)
from fleetsense.splits import Fold, assign_zone_tiers


def test_seasonal_naive_first_week_is_null_and_copies_168h():
    start = datetime(2025, 1, 1, 0, 0)
    con = make_spine_con(10, start, 200, lambda i: i * 2)
    other = [(20, start + timedelta(hours=i), 1000 + i, "Queens", "Boro Zone", 0) for i in range(200)]
    con.executemany("INSERT INTO spine VALUES (?, ?, ?, ?, ?, ?)", other)

    add_seasonal_naive_prediction(con, "spine", "preds")
    assert count_first_week_non_null(con, "preds") == 0

    z10 = con.execute(
        "SELECT seasonal_naive_raw FROM preds WHERE zone_id = 10 AND pickup_hour = ?",
        [start + timedelta(hours=168)],
    ).fetchone()[0]
    z20 = con.execute(
        "SELECT seasonal_naive_raw FROM preds WHERE zone_id = 20 AND pickup_hour = ?",
        [start + timedelta(hours=168)],
    ).fetchone()[0]
    assert z10 == 0.0
    assert z20 == 1000.0


def test_assign_zone_tiers_is_cutoff_scoped():
    start = datetime(2025, 1, 1, 0, 0)
    con = duckdb.connect()
    con.execute("CREATE TABLE s (zone_id INTEGER, pickup_hour TIMESTAMP, trips BIGINT)")
    # Zone 1: 0 trips before cutoff, massive spike after cutoff -> must stay 'sparse'
    # Zone 2: 100 trips/hr -> annualized 876,000 -> 'high'
    cutoff = start + timedelta(hours=9)
    rows = []
    for i in range(20):
        ts = start + timedelta(hours=i)
        rows.append((1, ts, 0 if ts <= cutoff else 10_000))
        rows.append((2, ts, 100))
    con.executemany("INSERT INTO s VALUES (?, ?, ?)", rows)

    assign_zone_tiers(con, "s", cutoff, "tiers")
    tiers = dict(con.execute("SELECT zone_id, zone_tier FROM tiers").fetchall())
    assert tiers == {1: "sparse", 2: "high"}


def test_score_predictions_exact_metrics_and_zero_wape():
    con = duckdb.connect()
    con.execute("CREATE TABLE p (actual_trips DOUBLE, seasonal_naive_raw DOUBLE)")
    con.executemany(
        "INSERT INTO p VALUES (?, ?)",
        [(10.0, 12.0), (20.0, 16.0), (0.0, -5.0)],  # -5 clips to 0
    )
    m = score_predictions(con, "p")
    assert m["n_rows"] == 3
    assert m["mae"] == pytest.approx((2.0 + 4.0 + 0.0) / 3.0)
    assert m["rmse"] == pytest.approx(((4.0 + 16.0 + 0.0) / 3.0) ** 0.5)
    assert m["wape"] == pytest.approx(6.0 / 30.0)
    assert m["bias"] == pytest.approx((2.0 - 4.0 + 0.0) / 3.0)

    con.execute("DELETE FROM p")
    con.execute("INSERT INTO p VALUES (0.0, 0.0)")
    assert score_predictions(con, "p")["wape"] is None


def test_evaluate_and_log_one_mlflow_run(tmp_path):
    start = datetime(2025, 1, 1, 0, 0)
    n_hours = 400
    con = make_spine_con(10, start, n_hours, lambda i: 5 + (i % 24))
    pq = tmp_path / "hourly_features.parquet"
    con.execute(f"COPY spine TO '{pq.as_posix()}' (FORMAT PARQUET)")
    con.close()

    folds = (
        Fold("fold_1", start, start + timedelta(hours=200), start + timedelta(hours=201), start + timedelta(hours=224)),
        Fold("fold_2", start, start + timedelta(hours=250), start + timedelta(hours=251), start + timedelta(hours=274)),
    )
    out_dir = tmp_path / "tables"
    folds_df, segments_df, summary = evaluate_seasonal_naive(pq, folds=folds, out_dir=out_dir)

    assert list(folds_df["fold_id"]) == ["fold_1", "fold_2"]
    assert summary["first_week_non_null_count"] == 0
    assert (out_dir / "seasonal_naive_folds.csv").exists()
    assert (out_dir / "seasonal_naive_by_segment.csv").exists()
    assert not segments_df.empty

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    exp_name = "test-fleetsense-baseline"
    run_id = log_baseline_to_mlflow(
        folds_df=folds_df,
        summary=summary,
        seed=42,
        experiment_name=exp_name,
        tracking_uri=tracking_uri,
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name(exp_name)
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.info.run_id == run_id
    assert run.data.params["data_version"].startswith("tlc-yellow-2025-01")
    assert run.data.params["random_seed"] == "42"
    assert run.data.params["model_name"] == "seasonal_naive_168h"
    for key in ("mae", "rmse", "wape", "bias", "fold_1_mae", "fold_2_mae"):
        assert key in run.data.metrics
    # Reset global tracking URI after test isolation
    mlflow.set_tracking_uri("")

import numpy as np
import pandas as pd
import pytest

from fleetsense.shifts import (
    aggregate_hourly_to_shifts as agg_shifts,
)
from fleetsense.shifts import (
    apply_intervals,
    assign_shift_id,
    evaluate_cr2_shifts,
    fit_residual_quantiles,
    pinball_loss,
    score_interval_coverage,
)


def test_assign_shift_id_all_hours():
    expected = (["S1"] * 4) + (["S2"] * 4) + (["S3"] * 4) + (["S4"] * 4) + (["S5"] * 4) + (["S6"] * 4)
    assert [assign_shift_id(h) for h in range(24)] == expected
    with pytest.raises(ValueError):
        assign_shift_id(24)


def test_aggregate_hourly_to_shifts_checks_four_hours_and_sums():
    times = pd.date_range("2025-12-01 00:00", periods=8, freq="h")
    df = pd.DataFrame(
        {
            "zone_id": [10] * 8,
            "pickup_hour": times,
            "actual_trips": [1, 2, 3, 4, 10, 20, 30, 40],
            "pred_lgbm_l1": [2, 2, 2, 2, 25, 25, 25, 25],
        }
    )
    shifts = agg_shifts(df, group_id_col="zone_id", value_cols=("actual_trips", "pred_lgbm_l1"))
    assert len(shifts) == 2
    assert list(shifts["shift_id"]) == ["S1", "S2"]
    assert list(shifts["n_hours"]) == [4, 4]
    assert list(shifts["actual_trips"]) == [10, 100]
    assert list(shifts["pred_lgbm_l1"]) == [8, 100]
    assert shifts["shift_end"].iloc[0] == "2025-12-01T04:00:00"

    # Drop one hour -> completeness guard must fail
    with pytest.raises(ValueError, match="Incomplete shift block"):
        agg_shifts(df.iloc[:7], group_id_col="zone_id", value_cols=("actual_trips",))


def test_fit_apply_intervals_coverage_and_pinball():
    cal_df = pd.DataFrame(
        {
            "zone_tier": ["high"] * 40,
            "shift_id": ["S1"] * 40,
            "actual_trips": np.linspace(80.0, 120.0, 40),
            "pred_lgbm_l1": np.full(40, 100.0),
        }
    )
    cal = fit_residual_quantiles(cal_df, "zone_tier", "actual_trips", "pred_lgbm_l1", min_samples=30)
    target = pd.DataFrame(
        {
            "zone_tier": ["high", "high", "sparse"],
            "shift_id": ["S1", "S1", "S6"],
            "actual_trips": [100.0, 150.0, 0.0],
            "pred_lgbm_l1": [100.0, 5.0, 1.0],
            "baseline_pred": [98.0, 10.0, 0.0],
        }
    )
    scored = apply_intervals(target, cal, "zone_tier", "pred_lgbm_l1")
    assert (scored["interval_lower"] >= 0.0).all()
    assert (scored["interval_upper"] >= scored["interval_lower"]).all()

    cov = score_interval_coverage(scored)
    # Row 0 (100 inside ~[84, 116]) covered; row 1 (150 outside) not; row 2 (0 inside [0, ~17]) covered
    assert cov["n_shifts"] == 3
    assert cov["coverage_pct"] == pytest.approx(200.0 / 3.0)
    assert pinball_loss(np.array([10.0]), np.array([8.0]), 0.1) == pytest.approx(0.2)
    assert pinball_loss(np.array([10.0]), np.array([12.0]), 0.1) == pytest.approx(1.8)


def test_evaluate_cr2_shifts_uses_only_prior_folds(tmp_path):
    # 3 folds x 1 day (24h = 6 shifts) x 2 zones; fold_3 has huge spike that must not leak into fold_2
    mapping = pd.DataFrame(
        {
            "zone_id": [10, 20],
            "borough": ["Manhattan", "Queens"],
            "zone": ["A", "B"],
            "service_zone": ["Yellow Zone", "Boro Zone"],
            "district_id": ["manhattan_midtown", "queens"],
            "district_name": ["Midtown Manhattan", "Queens"],
            "district_group": ["Manhattan", "Queens"],
        }
    )
    map_csv = tmp_path / "map.csv"
    mapping.to_csv(map_csv, index=False)

    rows = []
    for fid, offset in (("fold_1", 0.0), ("fold_2", 1.0), ("fold_3", 500.0)):
        times = pd.date_range("2025-10-01 00:00", periods=24, freq="h")
        for zid in (10, 20):
            for ts in times:
                rows.append(
                    {
                        "fold_id": fid,
                        "zone_id": zid,
                        "zone_tier": "high",
                        "pickup_hour": ts,
                        "actual_trips": 10.0 + offset,
                        "pred_lgbm_l1": 10.0,
                        "baseline_pred": 10.0,
                    }
                )
    pred_pq = tmp_path / "preds.parquet"
    pd.DataFrame(rows).to_parquet(pred_pq, index=False)

    fold_df, cov_df, summary = evaluate_cr2_shifts(
        fold_predictions_path=pred_pq,
        mapping_path=map_csv,
        out_dir=tmp_path / "tables",
        serving_intervals_path=tmp_path / "shift_intervals.json",
        log_mlflow=False,
    )
    assert list(fold_df["segment"]) == ["fold_2", "fold_3"]
    # On fold_2, prior fold_1 residuals were all 0 -> width MUST be 0 (proves fold_3 didn't leak!)
    f2_width = float(fold_df.loc[fold_df["segment"] == "fold_2", "mean_width"].iloc[0])
    assert f2_width == 0.0
    assert (tmp_path / "shift_intervals.json").exists()
    assert not cov_df.empty
    assert summary["oos_eval_folds"] == ["fold_2", "fold_3"]

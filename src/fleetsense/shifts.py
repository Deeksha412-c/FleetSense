"""CR-2 four-hour shift forecasts, conformal prediction intervals, and coverage reporting.

Aggregates hourly zone (and rolled-up district) forecasts into six 4-hour shifts
per day (``S1``-``S6``, 42 shifts per 7-day horizon), asserts every shift block
contains exactly 4 hours, calibrates asymmetric nominal 80% prediction intervals
``[q10, q90]`` strictly from prior-fold residuals (zero leakage), reports
empirical coverage (PICP), width, and pinball loss against actuals, saves
``data/serving/shift_intervals.json``, and logs CR-2 metrics to MLflow.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from fleetsense.config import (
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    RANDOM_SEED,
    REPORTS_TABLES_DIR,
)
from fleetsense.districts import (
    DISTRICT_MAP_PATH,
    FOLD_PREDICTIONS_PATH,
    load_district_mapping,
    rollup_zone_forecasts_to_districts,
)
from fleetsense.train import compute_metrics

log = logging.getLogger("fleetsense")

SHIFT_INTERVALS_PATH = Path("data/serving/shift_intervals.json")
INTERVAL_LEVEL = 0.80
ALPHA_LOW = (1.0 - INTERVAL_LEVEL) / 2.0   # 0.10
ALPHA_HIGH = 1.0 - ALPHA_LOW               # 0.90
MIN_GROUP_SAMPLES = 30
MODEL_PRED_COL = "pred_lgbm_l1"
CHAMPION_MODEL_NAME = "lgbm_l1"

SHIFT_DEFS: tuple[tuple[str, str, int, int], ...] = (
    ("S1", "00:00-03:59", 0, 3),
    ("S2", "04:00-07:59", 4, 7),
    ("S3", "08:00-11:59", 8, 11),
    ("S4", "12:00-15:59", 12, 15),
    ("S5", "16:00-19:59", 16, 19),
    ("S6", "20:00-23:59", 20, 23),
)
SHIFT_LABELS: dict[str, str] = {sid: label for sid, label, _, _ in SHIFT_DEFS}
SHIFT_ORDER: dict[str, int] = {sid: i for i, (sid, _, _, _) in enumerate(SHIFT_DEFS)}


def assign_shift_id(hour: int) -> str:
    """Map hour of day (0..23) to its 4-hour operational shift ID (S1..S6)."""
    if not 0 <= hour <= 23:
        raise ValueError(f"hour must be in 0..23, got {hour}")
    return f"S{(hour // 4) + 1}"


def aggregate_hourly_to_shifts(
    hourly_df: pd.DataFrame,
    group_id_col: str,
    value_cols: tuple[str, ...],
    extra_group_cols: tuple[str, ...] = (),
    require_complete_blocks: bool = True,
) -> pd.DataFrame:
    """Sum hourly demand/forecasts into 4-hour shifts, asserting 4 hours per block."""
    df = hourly_df.copy()
    ts = pd.to_datetime(df["pickup_hour"])
    df["service_date"] = ts.dt.strftime("%Y-%m-%d")
    df["shift_id"] = [assign_shift_id(int(h)) for h in ts.dt.hour]

    group_cols = [*extra_group_cols, group_id_col, "service_date", "shift_id"]
    agg_spec: dict[str, Any] = {col: (col, "sum") for col in value_cols}
    agg_spec["n_hours"] = ("pickup_hour", "count")
    agg_spec["shift_start"] = ("pickup_hour", "min")
    shifts = df.groupby(group_cols, as_index=False, sort=True).agg(**agg_spec)

    if require_complete_blocks and not (shifts["n_hours"] == 4).all():
        bad = shifts[shifts["n_hours"] != 4].head(5).to_dict(orient="records")
        raise ValueError(f"Incomplete shift block(s) found (expected 4 hours each): {bad}")

    shifts["shift_label"] = shifts["shift_id"].map(SHIFT_LABELS)
    start_ts = pd.to_datetime(shifts["shift_start"])
    shifts["shift_start"] = start_ts.dt.strftime("%Y-%m-%dT%H:%M:%S")
    shifts["shift_end"] = (start_ts + pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%dT%H:%M:%S")
    return shifts


def fit_residual_quantiles(
    cal_df: pd.DataFrame,
    group_col: str,
    actual_col: str,
    pred_col: str,
    alpha_low: float = ALPHA_LOW,
    alpha_high: float = ALPHA_HIGH,
    min_samples: int = MIN_GROUP_SAMPLES,
) -> dict[str, Any]:
    """Fit signed empirical residual quantiles ``actual - pred`` with global fallback."""
    if cal_df.empty:
        raise ValueError("Calibration dataframe must not be empty")
    resid = (
        cal_df[actual_col].to_numpy(dtype=np.float64)
        - cal_df[pred_col].to_numpy(dtype=np.float64)
    )
    global_q = (
        float(np.quantile(resid, alpha_low)),
        float(np.quantile(resid, alpha_high)),
    )

    by_group_shift: dict[str, list[float]] = {}
    by_group: dict[str, list[float]] = {}
    by_shift: dict[str, list[float]] = {}

    tmp = cal_df[[group_col, "shift_id"]].copy()
    tmp["_resid"] = resid

    for sid, gdf in tmp.groupby("shift_id", sort=True):
        if len(gdf) >= min_samples:
            r = gdf["_resid"].to_numpy()
            by_shift[str(sid)] = [float(np.quantile(r, alpha_low)), float(np.quantile(r, alpha_high))]

    for grp, gdf in tmp.groupby(group_col, sort=True):
        if len(gdf) >= min_samples:
            r = gdf["_resid"].to_numpy()
            by_group[str(grp)] = [float(np.quantile(r, alpha_low)), float(np.quantile(r, alpha_high))]

    for (grp, sid), gdf in tmp.groupby([group_col, "shift_id"], sort=True):
        if len(gdf) >= min_samples:
            r = gdf["_resid"].to_numpy()
            by_group_shift[f"{grp}|{sid}"] = [
                float(np.quantile(r, alpha_low)),
                float(np.quantile(r, alpha_high)),
            ]

    return {
        "group_col": group_col,
        "alpha_low": alpha_low,
        "alpha_high": alpha_high,
        "min_samples": min_samples,
        "n_calibration_rows": len(cal_df),
        "global": [global_q[0], global_q[1]],
        "by_shift": by_shift,
        "by_group": by_group,
        "by_group_shift": by_group_shift,
    }


def lookup_quantile(cal: dict[str, Any], group_val: str, shift_id: str) -> tuple[float, float]:
    """Look up ``(q_low, q_high)`` using hierarchical fallback."""
    pair_key = f"{group_val}|{shift_id}"
    if pair_key in cal["by_group_shift"]:
        q = cal["by_group_shift"][pair_key]
    elif group_val in cal["by_group"]:
        q = cal["by_group"][group_val]
    elif shift_id in cal["by_shift"]:
        q = cal["by_shift"][shift_id]
    else:
        q = cal["global"]
    return float(q[0]), float(q[1])


def apply_intervals(
    shifts_df: pd.DataFrame,
    cal: dict[str, Any],
    group_col: str,
    pred_col: str,
) -> pd.DataFrame:
    """Attach clipped non-negative ``interval_lower`` and ``interval_upper`` columns."""
    out = shifts_df.copy()
    lows = np.empty(len(out), dtype=np.float64)
    highs = np.empty(len(out), dtype=np.float64)
    preds = np.clip(out[pred_col].to_numpy(dtype=np.float64), 0.0, None)
    groups = out[group_col].astype(str).to_numpy()
    sids = out["shift_id"].astype(str).to_numpy()

    for i in range(len(out)):
        q_lo, q_hi = lookup_quantile(cal, groups[i], sids[i])
        lo = max(0.0, preds[i] + q_lo)
        hi = max(lo, preds[i] + q_hi)
        lows[i] = lo
        highs[i] = hi

    out["interval_lower"] = lows
    out["interval_upper"] = highs
    out["interval_level"] = float(cal["alpha_high"] - cal["alpha_low"])
    return out


def pinball_loss(actual: np.ndarray, forecast: np.ndarray, alpha: float) -> float:
    """Mean pinball (quantile) loss at quantile level ``alpha``."""
    diff = np.asarray(actual, dtype=np.float64) - np.asarray(forecast, dtype=np.float64)
    return float(np.mean(np.where(diff >= 0.0, alpha * diff, (alpha - 1.0) * diff)))


def score_interval_coverage(
    df: pd.DataFrame,
    actual_col: str = "actual_trips",
    pred_col: str = MODEL_PRED_COL,
    baseline_col: str = "baseline_pred",
) -> dict[str, float | int | None]:
    """Compute PICP coverage, mean interval width, pinball losses, and shift MAE."""
    y = df[actual_col].to_numpy(dtype=np.float64)
    p = df[pred_col].to_numpy(dtype=np.float64)
    b = df[baseline_col].to_numpy(dtype=np.float64)
    lo = df["interval_lower"].to_numpy(dtype=np.float64)
    hi = df["interval_upper"].to_numpy(dtype=np.float64)

    contained = (y >= lo) & (y <= hi)
    pt = compute_metrics(y, p, b)
    return {
        "n_shifts": len(df),
        "coverage_pct": 100.0 * float(np.mean(contained)),
        "mean_width": float(np.mean(hi - lo)),
        "pinball_p10": pinball_loss(y, lo, ALPHA_LOW),
        "pinball_p90": pinball_loss(y, hi, ALPHA_HIGH),
        "mae": float(pt["mae"]),
        "sn_mae": float(pt["sn_mae"]),
        "mae_skill_pct_vs_sn": (
            100.0 * float(pt["mae_skill_vs_sn"]) if pt["mae_skill_vs_sn"] is not None else None
        ),
        "bias": float(pt["bias"]),
    }


def evaluate_cr2_shifts(
    fold_predictions_path: Path | str = FOLD_PREDICTIONS_PATH,
    mapping_path: Path | str = DISTRICT_MAP_PATH,
    out_dir: Path | str = REPORTS_TABLES_DIR,
    serving_intervals_path: Path | str = SHIFT_INTERVALS_PATH,
    model_col: str = MODEL_PRED_COL,
    log_mlflow: bool = True,
    experiment_name: str = MLFLOW_EXPERIMENT,
    tracking_uri: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Evaluate 4-hour shifts with leak-free prior-fold conformal intervals and save outputs."""
    preds_df = pd.read_parquet(fold_predictions_path)
    mapping_df = load_district_mapping(mapping_path)

    # 1. Zone-level 4-hour shift aggregation (asserts exactly 4 hours per block)
    zone_shifts = aggregate_hourly_to_shifts(
        preds_df,
        group_id_col="zone_id",
        value_cols=("actual_trips", model_col, "baseline_pred"),
        extra_group_cols=("fold_id", "zone_tier"),
        require_complete_blocks=True,
    )

    # 2. District-level 4-hour shift aggregation
    dist_hourly = rollup_zone_forecasts_to_districts(
        preds_df,
        mapping_df,
        value_cols=("actual_trips", model_col, "baseline_pred"),
        time_cols=("fold_id", "pickup_hour"),
    )
    dist_shifts = aggregate_hourly_to_shifts(
        dist_hourly,
        group_id_col="district_id",
        value_cols=("actual_trips", model_col, "baseline_pred"),
        extra_group_cols=("fold_id",),
        require_complete_blocks=True,
    )

    # 3. Leak-free out-of-sample conformal calibration: fold_k uses strictly prior folds < k
    fold_order = sorted(zone_shifts["fold_id"].unique().tolist())
    zone_eval_parts: list[pd.DataFrame] = []
    dist_eval_parts: list[pd.DataFrame] = []

    for i in range(1, len(fold_order)):
        prior_folds = fold_order[:i]
        target_fold = fold_order[i]

        z_cal = fit_residual_quantiles(
            zone_shifts[zone_shifts["fold_id"].isin(prior_folds)],
            group_col="zone_tier",
            actual_col="actual_trips",
            pred_col=model_col,
        )
        z_scored = apply_intervals(
            zone_shifts[zone_shifts["fold_id"] == target_fold],
            z_cal,
            group_col="zone_tier",
            pred_col=model_col,
        )
        zone_eval_parts.append(z_scored)

        d_cal = fit_residual_quantiles(
            dist_shifts[dist_shifts["fold_id"].isin(prior_folds)],
            group_col="district_id",
            actual_col="actual_trips",
            pred_col=model_col,
        )
        d_scored = apply_intervals(
            dist_shifts[dist_shifts["fold_id"] == target_fold],
            d_cal,
            group_col="district_id",
            pred_col=model_col,
        )
        dist_eval_parts.append(d_scored)

    z_oos = pd.concat(zone_eval_parts, ignore_index=True)
    d_oos = pd.concat(dist_eval_parts, ignore_index=True)

    # 4. Build coverage & fold score tables
    cov_rows: list[dict[str, Any]] = []
    z_ov = score_interval_coverage(z_oos, pred_col=model_col)
    cov_rows.append({"level": "zone_overall", "segment": "all_oos_folds", **z_ov})

    for col_name in ("fold_id", "zone_tier", "shift_id"):
        for val, sdf in z_oos.groupby(col_name, sort=True):
            cov_rows.append(
                {"level": f"zone_{col_name}", "segment": str(val), **score_interval_coverage(sdf, pred_col=model_col)}
            )

    d_ov = score_interval_coverage(d_oos, pred_col=model_col)
    cov_rows.append({"level": "district_overall", "segment": "all_oos_folds", **d_ov})
    for did, ddf in d_oos.groupby("district_id", sort=True):
        cov_rows.append(
            {"level": "district", "segment": str(did), **score_interval_coverage(ddf, pred_col=model_col)}
        )

    coverage_df = pd.DataFrame(cov_rows)
    fold_df = coverage_df[coverage_df["level"] == "zone_fold_id"].reset_index(drop=True)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cov_csv = out_path / "shift_interval_coverage.csv"
    fold_csv = out_path / "shift_forecast_folds.csv"
    coverage_df.to_csv(cov_csv, index=False)
    fold_df.to_csv(fold_csv, index=False)

    # 5. Fit final serving calibrators on all completed backtest folds (<= 2025-12-07)
    final_zone_cal = fit_residual_quantiles(
        zone_shifts, group_col="zone_tier", actual_col="actual_trips", pred_col=model_col
    )
    final_dist_cal = fit_residual_quantiles(
        dist_shifts, group_col="district_id", actual_col="actual_trips", pred_col=model_col
    )
    bundle = {
        "model_name": CHAMPION_MODEL_NAME,
        "interval_level": INTERVAL_LEVEL,
        "calibration_method": "split_conformal_signed_residuals",
        "calibration_folds": fold_order,
        "oos_eval_folds": fold_order[1:],
        "backtest_zone_coverage_pct": round(float(z_ov["coverage_pct"]), 2),
        "backtest_zone_mean_width": round(float(z_ov["mean_width"]), 2),
        "backtest_district_coverage_pct": round(float(d_ov["coverage_pct"]), 2),
        "backtest_district_mean_width": round(float(d_ov["mean_width"]), 2),
        "zone_calibrator": final_zone_cal,
        "district_calibrator": final_dist_cal,
    }
    int_path = Path(serving_intervals_path)
    int_path.parent.mkdir(parents=True, exist_ok=True)
    int_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    run_id = None
    if log_mlflow:
        uri = tracking_uri if tracking_uri is not None else (MLFLOW_TRACKING_URI or None)
        if uri:
            mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name="lgbm_l1_cr2_shifts") as run:
            mlflow.set_tags({"phase": "2", "cr": "CR-2", "prd_ref": "AC-2.4"})
            mlflow.log_params(
                {
                    "model_name": CHAMPION_MODEL_NAME,
                    "shift_hours": 4,
                    "n_shifts_per_week": 42,
                    "interval_level": INTERVAL_LEVEL,
                    "calibration_method": "split_conformal_signed_residuals",
                    "oos_eval_folds": ",".join(fold_order[1:]),
                    "calibration_folds": ",".join(fold_order),
                    "min_group_samples": MIN_GROUP_SAMPLES,
                    "random_seed": RANDOM_SEED,
                }
            )
            mlflow.log_metrics(
                {
                    "shift_zone_coverage_pct": float(z_ov["coverage_pct"]),
                    "shift_zone_mean_width": float(z_ov["mean_width"]),
                    "shift_zone_pinball_p10": float(z_ov["pinball_p10"]),
                    "shift_zone_pinball_p90": float(z_ov["pinball_p90"]),
                    "shift_zone_mae": float(z_ov["mae"]),
                    "shift_zone_sn_mae": float(z_ov["sn_mae"]),
                    "shift_zone_mae_skill_pct_vs_sn": float(z_ov["mae_skill_pct_vs_sn"]),
                    "shift_district_coverage_pct": float(d_ov["coverage_pct"]),
                    "shift_district_mean_width": float(d_ov["mean_width"]),
                    "shift_district_mae": float(d_ov["mae"]),
                    "shift_district_sn_mae": float(d_ov["sn_mae"]),
                }
            )
            mlflow.log_artifact(str(cov_csv))
            mlflow.log_artifact(str(fold_csv))
            mlflow.log_artifact(str(int_path))
            run_id = run.info.run_id

    summary = {
        "zone_overall": z_ov,
        "district_overall": d_ov,
        "oos_eval_folds": fold_order[1:],
        "coverage_csv": str(cov_csv),
        "fold_csv": str(fold_csv),
        "intervals_json": str(int_path),
        "mlflow_run_id": run_id,
    }
    return fold_df, coverage_df, summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description="Evaluate CR-2 4-hour shifts and prediction intervals")
    ap.add_argument("--predictions", default=str(FOLD_PREDICTIONS_PATH))
    ap.add_argument("--mapping", default=str(DISTRICT_MAP_PATH))
    ap.add_argument("--out-dir", default=str(REPORTS_TABLES_DIR))
    ap.add_argument("--intervals-out", default=str(SHIFT_INTERVALS_PATH))
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    _, coverage_df, summary = evaluate_cr2_shifts(
        fold_predictions_path=args.predictions,
        mapping_path=args.mapping,
        out_dir=args.out_dir,
        serving_intervals_path=args.intervals_out,
        log_mlflow=not args.no_mlflow,
    )
    print("CR-2 4-hour shift prediction interval coverage (nominal 80.0%, strictly prior-fold calibrated):")
    print(
        coverage_df[
            ["level", "segment", "n_shifts", "coverage_pct", "mean_width", "mae", "sn_mae", "mae_skill_pct_vs_sn"]
        ].to_string(index=False)
    )
    print(f"\nWrote: {summary['coverage_csv']}, {summary['fold_csv']}, {summary['intervals_json']}")
    if summary["mlflow_run_id"]:
        print(f"MLflow run_id: {summary['mlflow_run_id']}")


if __name__ == "__main__":
    main()

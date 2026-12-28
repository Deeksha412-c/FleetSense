"""Train and compare LightGBM and statsmodels time-series models vs seasonal-naive.

Evaluates all models on the exact same expanding-window rolling-origin folds
(``DEFAULT_FOLDS`` in ``fleetsense.splits``), saves side-by-side comparison tables
to ``reports/tables/``, saves fold predictions and model artifacts under ``data/models/``
(git-ignored), and logs each candidate model run to MLflow (PRD FR-2.03, FR-2.04, FR-2.05).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import random
import subprocess
import time
import warnings
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.forecasting.stl import STLForecast

from fleetsense.config import (
    FEATURES_PATH,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    RANDOM_SEED,
    REPORTS_TABLES_DIR,
)
from fleetsense.splits import (
    DEFAULT_FOLDS,
    SPECIAL_ZONE_IDS,
    Fold,
    assign_zone_tiers,
    hour_band_sql,
)

log = logging.getLogger("fleetsense")

MODELS_DIR = Path("data/models")
BASELINE_NAME = "seasonal_naive_168h"
STL_PERIOD_HOURS = 168
STL_LOOKBACK_WEEKS = 8
HORIZON_HOURS = 168

CATEGORICAL_COLS: tuple[str, ...] = (
    "zone_id",
    "borough",
    "service_zone",
    "zone_tier",
)

NUMERIC_FEATURE_COLS: tuple[str, ...] = (
    "is_airport",
    "hour",
    "dayofweek",
    "is_weekend",
    "day_of_month",
    "month",
    "week_of_year",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_dst_spring_forward",
    "is_dst_fall_back",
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
)

FEATURE_COLS: tuple[str, ...] = CATEGORICAL_COLS + NUMERIC_FEATURE_COLS


def _file_sha256_prefix(path: Path, n_chars: int = 12) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n_chars]


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def prepare_fold_data(
    features_parquet: Path | str,
    fold: Fold,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Load strictly isolated train/eval frames for one fold with fold-scoped ``zone_tier``."""
    if fold.eval_start <= fold.origin:
        raise ValueError(f"Fold {fold.fold_id}: eval_start must be strictly after origin")

    con = duckdb.connect()
    try:
        con.execute(
            "CREATE TEMP TABLE _feat AS SELECT * FROM read_parquet(?)",
            [str(features_parquet)],
        )
        assign_zone_tiers(con, "_feat", fold.origin, "_fold_tiers")
        band_sql = hour_band_sql("f.hour")
        select_cols = ", ".join(
            f"t.{c}" if c == "zone_tier" else f"f.{c}" for c in FEATURE_COLS
        )
        train_df = con.execute(
            f"""
            SELECT {select_cols}, f.trips::DOUBLE AS target
            FROM _feat f
            JOIN _fold_tiers t USING (zone_id)
            WHERE f.pickup_hour BETWEEN CAST(? AS TIMESTAMP) AND CAST(? AS TIMESTAMP)
              AND f.rolling_mean_672h_lag168 IS NOT NULL
            ORDER BY f.zone_id, f.pickup_hour
            """,
            [fold.train_start, fold.origin],
        ).df()
        eval_df = con.execute(
            f"""
            SELECT
                f.zone_id AS meta_zone_id,
                f.pickup_hour AS meta_pickup_hour,
                {band_sql} AS meta_hour_band,
                t.zone_tier AS meta_zone_tier,
                f.lag_168h::DOUBLE AS meta_baseline,
                f.trips::DOUBLE AS meta_actual,
                {select_cols}
            FROM _feat f
            JOIN _fold_tiers t USING (zone_id)
            WHERE f.pickup_hour BETWEEN CAST(? AS TIMESTAMP) AND CAST(? AS TIMESTAMP)
            ORDER BY f.zone_id, f.pickup_hour
            """,
            [fold.eval_start, fold.eval_end],
        ).df()
    finally:
        con.close()

    if train_df.empty or eval_df.empty:
        raise ValueError(f"Fold {fold.fold_id}: train or eval window is empty")

    # Fit categorical vocabularies strictly on train rows <= origin
    x_train = train_df[list(FEATURE_COLS)].copy()
    x_eval = eval_df[list(FEATURE_COLS)].copy()
    for col in CATEGORICAL_COLS:
        cats = pd.Index(sorted(x_train[col].dropna().unique()))
        dtype = pd.CategoricalDtype(categories=cats)
        x_train[col] = x_train[col].astype(dtype)
        x_eval[col] = x_eval[col].astype(dtype)

    y_train = train_df["target"].to_numpy(dtype=np.float64)
    meta_eval = pd.DataFrame(
        {
            "fold_id": fold.fold_id,
            "zone_id": eval_df["meta_zone_id"].to_numpy(),
            "pickup_hour": eval_df["meta_pickup_hour"].to_numpy(),
            "hour_band": eval_df["meta_hour_band"].to_numpy(),
            "zone_tier": eval_df["meta_zone_tier"].to_numpy(),
            "actual_trips": eval_df["meta_actual"].to_numpy(dtype=np.float64),
            "baseline_pred": np.clip(eval_df["meta_baseline"].to_numpy(dtype=np.float64), 0.0, None),
        }
    )

    if np.isnan(y_train).any() or np.isnan(meta_eval["baseline_pred"].to_numpy()).any():
        raise ValueError(f"Fold {fold.fold_id}: unexpected NaN values in target or baseline")
    return x_train, y_train, x_eval, meta_eval


def train_predict_lgbm(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_eval: pd.DataFrame,
    objective: str = "poisson",
    seed: int = RANDOM_SEED,
    params: dict[str, Any] | None = None,
) -> tuple[lgb.LGBMRegressor, np.ndarray]:
    """Train a LightGBM regressor on the fold training window and predict clipped demand."""
    _set_seeds(seed)
    cfg: dict[str, Any] = {
        "objective": objective,
        "n_estimators": 400,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }
    if params:
        cfg.update(params)

    model = lgb.LGBMRegressor(**cfg)
    cat_cols = [c for c in CATEGORICAL_COLS if c in x_train.columns]
    model.fit(x_train, y_train, categorical_feature=cat_cols)
    preds = np.clip(model.predict(x_eval).astype(np.float64), 0.0, None)
    return model, preds


def forecast_zone_stl_arima(
    y_values: np.ndarray,
    start_timestamp: pd.Timestamp,
    horizon: int = HORIZON_HOURS,
    period: int = STL_PERIOD_HOURS,
) -> tuple[np.ndarray, float | None, bool]:
    """Forecast one zone using STLForecast + ARIMA(1,0,0), with safe naive fallback."""
    y_arr = np.asarray(y_values, dtype=np.float64)
    if len(y_arr) == 0:
        return np.zeros(horizon, dtype=np.float64), None, True

    # Strictly zero demand history across the lookback window -> predict zero cleanly
    if float(np.max(y_arr)) == 0.0:
        return np.zeros(horizon, dtype=np.float64), 0.0, False

    if len(y_arr) < 2 * period:
        reps = math.ceil(horizon / min(period, len(y_arr)))
        tail = y_arr[-min(period, len(y_arr)) :]
        return np.clip(np.tile(tail, reps)[:horizon], 0.0, None), None, True

    idx = pd.date_range(start=start_timestamp, periods=len(y_arr), freq="h")
    series = pd.Series(y_arr, index=idx)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = STLForecast(
                series,
                ARIMA,
                model_kwargs={"order": (1, 0, 0)},
                period=period,
                seasonal=7,
                robust=True,
            )
            res = model.fit()
            fc = np.clip(res.forecast(horizon).to_numpy(dtype=np.float64), 0.0, None)
            if not np.all(np.isfinite(fc)):
                raise ValueError("Non-finite forecast")
            phi = None
            try:
                phi = float(res.model_result.arparams[0])
            except (AttributeError, IndexError, TypeError):
                phi = None
            return fc, phi, False
    except (ValueError, np.linalg.LinAlgError, RuntimeError):
        tail = y_arr[-period:]
        reps = math.ceil(horizon / period)
        return np.clip(np.tile(tail, reps)[:horizon], 0.0, None), None, True


def _stl_worker(task: tuple[int, np.ndarray, str, int, int]) -> tuple[int, np.ndarray, float | None, bool]:
    zone_id, y_values, start_iso, horizon, period = task
    fc, phi, fallback = forecast_zone_stl_arima(
        y_values=y_values,
        start_timestamp=pd.Timestamp(start_iso),
        horizon=horizon,
        period=period,
    )
    return zone_id, fc, phi, fallback


def train_predict_statsmodels(
    features_parquet: Path | str,
    fold: Fold,
    period: int = STL_PERIOD_HOURS,
    lookback_weeks: int = STL_LOOKBACK_WEEKS,
    max_workers: int = 8,
) -> tuple[np.ndarray, list[dict[str, Any]], int]:
    """Forecast all zones for one fold using statsmodels STLForecast + ARIMA(1,0,0)."""
    horizon = int((fold.eval_end - fold.eval_start).total_seconds() // 3600) + 1
    lookback_hours = lookback_weeks * period
    hist_start = fold.origin - pd.Timedelta(hours=lookback_hours - 1)

    con = duckdb.connect()
    try:
        hist_df = con.execute(
            """
            SELECT zone_id, pickup_hour, trips::DOUBLE AS trips
            FROM read_parquet(?)
            WHERE pickup_hour BETWEEN CAST(? AS TIMESTAMP) AND CAST(? AS TIMESTAMP)
            ORDER BY zone_id, pickup_hour
            """,
            [str(features_parquet), hist_start, fold.origin],
        ).df()
        eval_zones = [
            int(r[0])
            for r in con.execute(
                """
                SELECT DISTINCT zone_id
                FROM read_parquet(?)
                WHERE pickup_hour BETWEEN CAST(? AS TIMESTAMP) AND CAST(? AS TIMESTAMP)
                ORDER BY zone_id
                """,
                [str(features_parquet), fold.eval_start, fold.eval_end],
            ).fetchall()
        ]
    finally:
        con.close()

    tasks: list[tuple[int, np.ndarray, str, int, int]] = []
    grouped = {int(z): g for z, g in hist_df.groupby("zone_id", sort=True)}
    for zid in eval_zones:
        g = grouped[zid]
        start_iso = pd.Timestamp(g["pickup_hour"].iloc[0]).isoformat()
        tasks.append((zid, g["trips"].to_numpy(dtype=np.float64), start_iso, horizon, period))

    if max_workers > 1 and len(tasks) > 10:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_stl_worker, tasks))
    else:
        results = [_stl_worker(t) for t in tasks]

    # Maintain exact (zone_id, pickup_hour) sort order to align with meta_eval
    results.sort(key=lambda r: r[0])
    preds = np.concatenate([r[1] for r in results])
    params_rows = [
        {"fold_id": fold.fold_id, "zone_id": zid, "ar1_phi": phi, "fallback": fb}
        for zid, _, phi, fb in results
    ]
    n_fallbacks = sum(1 for _, _, _, fb in results if fb)
    return preds, params_rows, n_fallbacks


def compute_metrics(
    actual: np.ndarray,
    pred: np.ndarray,
    baseline_pred: np.ndarray | None = None,
) -> dict[str, float | int | None]:
    """Compute MAE, RMSE, WAPE, bias, and optional relative MAE skill vs seasonal-naive."""
    y = np.asarray(actual, dtype=np.float64)
    p = np.clip(np.asarray(pred, dtype=np.float64), 0.0, None)
    if len(y) == 0:
        raise ValueError("Cannot compute metrics on an empty array")
    err = p - y
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    total_y = float(np.sum(y))
    wape = float(np.sum(abs_err) / total_y) if total_y > 0 else None
    bias = float(np.mean(err))

    sn_mae: float | None = None
    mae_skill_vs_sn: float | None = None
    if baseline_pred is not None:
        b = np.clip(np.asarray(baseline_pred, dtype=np.float64), 0.0, None)
        sn_mae = float(np.mean(np.abs(b - y)))
        mae_skill_vs_sn = (1.0 - mae / sn_mae) if sn_mae > 0 else None

    return {
        "n_rows": len(y),
        "total_actual": total_y,
        "mae": mae,
        "rmse": rmse,
        "wape": wape,
        "bias": bias,
        "sn_mae": sn_mae,
        "mae_skill_vs_sn": mae_skill_vs_sn,
    }


def build_comparison_tables(
    preds_df: pd.DataFrame,
    model_cols: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build per-fold, overall summary, and segmented comparison tables beside seasonal-naive."""
    fold_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    seg_rows: list[dict[str, Any]] = []

    special_mask = preds_df["zone_id"].isin(SPECIAL_ZONE_IDS)
    sn_col = model_cols[BASELINE_NAME]

    for fold_id, fdf in preds_df.groupby("fold_id", sort=True):
        y = fdf["actual_trips"].to_numpy()
        sn = fdf[sn_col].to_numpy()
        for model_name, col in model_cols.items():
            p = fdf[col].to_numpy()
            m = compute_metrics(y, p, sn)
            excl = compute_metrics(
                fdf.loc[~special_mask.loc[fdf.index], "actual_trips"].to_numpy(),
                fdf.loc[~special_mask.loc[fdf.index], col].to_numpy(),
                fdf.loc[~special_mask.loc[fdf.index], sn_col].to_numpy(),
            )
            fold_rows.append(
                {
                    "fold_id": fold_id,
                    "model_name": model_name,
                    "n_rows": m["n_rows"],
                    "mae": m["mae"],
                    "rmse": m["rmse"],
                    "wape": m["wape"],
                    "bias": m["bias"],
                    "mae_excl_special": excl["mae"],
                    "sn_mae": m["sn_mae"],
                    "mae_diff_vs_sn": m["mae"] - m["sn_mae"],
                    "mae_skill_pct_vs_sn": (
                        100.0 * m["mae_skill_vs_sn"] if m["mae_skill_vs_sn"] is not None else None
                    ),
                    "beats_sn": bool(m["mae"] < m["sn_mae"]) if model_name != BASELINE_NAME else False,
                }
            )

    y_all = preds_df["actual_trips"].to_numpy()
    sn_all = preds_df[sn_col].to_numpy()
    for model_name, col in model_cols.items():
        p_all = preds_df[col].to_numpy()
        m = compute_metrics(y_all, p_all, sn_all)
        excl = compute_metrics(
            preds_df.loc[~special_mask, "actual_trips"].to_numpy(),
            preds_df.loc[~special_mask, col].to_numpy(),
            preds_df.loc[~special_mask, sn_col].to_numpy(),
        )
        summary_rows.append(
            {
                "model_name": model_name,
                "n_rows": m["n_rows"],
                "mae": m["mae"],
                "rmse": m["rmse"],
                "wape": m["wape"],
                "bias": m["bias"],
                "mae_excl_special": excl["mae"],
                "rmse_excl_special": excl["rmse"],
                "sn_mae": m["sn_mae"],
                "mae_diff_vs_sn": m["mae"] - m["sn_mae"],
                "mae_skill_pct_vs_sn": (
                    100.0 * m["mae_skill_vs_sn"] if m["mae_skill_vs_sn"] is not None else None
                ),
                "beats_sn": bool(m["mae"] < m["sn_mae"]) if model_name != BASELINE_NAME else False,
            }
        )

        for seg_col in ("zone_tier", "hour_band"):
            for seg_val, sdf in preds_df.groupby(seg_col, sort=True):
                sm = compute_metrics(
                    sdf["actual_trips"].to_numpy(),
                    sdf[col].to_numpy(),
                    sdf[sn_col].to_numpy(),
                )
                seg_rows.append(
                    {
                        "model_name": model_name,
                        "segment_type": seg_col,
                        "segment": seg_val,
                        "n_rows": sm["n_rows"],
                        "total_actual": round(sm["total_actual"], 2),
                        "mae": sm["mae"],
                        "rmse": sm["rmse"],
                        "wape": sm["wape"],
                        "bias": sm["bias"],
                        "sn_mae": sm["sn_mae"],
                        "mae_skill_pct_vs_sn": (
                            100.0 * sm["mae_skill_vs_sn"]
                            if sm["mae_skill_vs_sn"] is not None
                            else None
                        ),
                        "beats_sn": (
                            bool(sm["mae"] < sm["sn_mae"])
                            if model_name != BASELINE_NAME
                            else False
                        ),
                    }
                )

    return pd.DataFrame(fold_rows), pd.DataFrame(summary_rows), pd.DataFrame(seg_rows)


def _log_model_run(
    model_name: str,
    model_family: str,
    params: dict[str, Any],
    folds_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    artifacts: Sequence[Path],
    experiment_name: str,
    tracking_uri: str | None,
) -> str:
    uri = tracking_uri if tracking_uri is not None else (MLFLOW_TRACKING_URI or None)
    if uri:
        mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)

    m_summary = summary_df[summary_df["model_name"] == model_name].iloc[0]
    m_folds = folds_df[folds_df["model_name"] == model_name]

    with mlflow.start_run(run_name=model_name) as run:
        mlflow.set_tags({"phase": "2", "model_family": model_family, "prd_ref": "FR-2.03"})
        mlflow.log_params(params)

        metrics: dict[str, float] = {
            "mae": float(m_summary["mae"]),
            "rmse": float(m_summary["rmse"]),
            "bias": float(m_summary["bias"]),
            "mae_excl_special": float(m_summary["mae_excl_special"]),
            "rmse_excl_special": float(m_summary["rmse_excl_special"]),
            "sn_mae": float(m_summary["sn_mae"]),
            "mae_diff_vs_sn": float(m_summary["mae_diff_vs_sn"]),
        }
        if pd.notna(m_summary["wape"]):
            metrics["wape"] = float(m_summary["wape"])
        if pd.notna(m_summary["mae_skill_pct_vs_sn"]):
            metrics["mae_skill_pct_vs_sn"] = float(m_summary["mae_skill_pct_vs_sn"])

        for rec in m_folds.to_dict(orient="records"):
            fid = rec["fold_id"]
            metrics[f"{fid}_mae"] = float(rec["mae"])
            metrics[f"{fid}_rmse"] = float(rec["rmse"])
            metrics[f"{fid}_bias"] = float(rec["bias"])
            metrics[f"{fid}_sn_mae"] = float(rec["sn_mae"])
            if pd.notna(rec["wape"]):
                metrics[f"{fid}_wape"] = float(rec["wape"])
            if pd.notna(rec["mae_skill_pct_vs_sn"]):
                metrics[f"{fid}_mae_skill_pct_vs_sn"] = float(rec["mae_skill_pct_vs_sn"])

        mlflow.log_metrics(metrics)
        for art in artifacts:
            if art.exists():
                mlflow.log_artifact(str(art))
        return run.info.run_id


def run_comparison(
    features_parquet: Path | str = FEATURES_PATH,
    folds: Sequence[Fold] = DEFAULT_FOLDS,
    out_dir: Path | str = REPORTS_TABLES_DIR,
    models_dir: Path | str = MODELS_DIR,
    seed: int = RANDOM_SEED,
    experiment_name: str = MLFLOW_EXPERIMENT,
    tracking_uri: str | None = None,
    max_workers: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Train LightGBM (Poisson & L1) and statsmodels STL+ARIMA across folds and compare."""
    t_start = time.perf_counter()
    feat_path = Path(features_parquet)
    out_path = Path(out_dir)
    mod_path = Path(models_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    mod_path.mkdir(parents=True, exist_ok=True)

    data_sha = _file_sha256_prefix(feat_path)
    git_sha = _git_sha()
    con = duckdb.connect()
    try:
        min_ts, max_ts, total_rows, total_trips = con.execute(
            "SELECT min(pickup_hour), max(pickup_hour), count(*), sum(trips)::BIGINT "
            "FROM read_parquet(?)",
            [str(feat_path)],
        ).fetchone()
    finally:
        con.close()
    data_version = f"tlc-yellow-{min_ts.strftime('%Y-%m')}..{max_ts.strftime('%Y-%m')}"

    fold_frames: list[pd.DataFrame] = []
    sm_param_rows: list[dict[str, Any]] = []
    sm_fallbacks_total = 0
    lgbm_last_models: dict[str, lgb.LGBMRegressor] = {}
    lgbm_train_seconds: dict[str, float] = {"lgbm_poisson": 0.0, "lgbm_l1": 0.0}
    sm_train_seconds = 0.0

    for fold in folds:
        print(f"\n--- {fold.fold_id} (origin={fold.origin}, eval={fold.eval_start}..{fold.eval_end}) ---")
        x_train, y_train, x_eval, meta_eval = prepare_fold_data(feat_path, fold)
        print(f"  train rows: {len(x_train):,} | eval rows: {len(x_eval):,}")

        for name, obj in (("lgbm_poisson", "poisson"), ("lgbm_l1", "regression_l1")):
            t0 = time.perf_counter()
            model, preds = train_predict_lgbm(x_train, y_train, x_eval, objective=obj, seed=seed)
            dt = time.perf_counter() - t0
            lgbm_train_seconds[name] += dt
            meta_eval[f"pred_{name}"] = preds
            lgbm_last_models[name] = model
            m = compute_metrics(meta_eval["actual_trips"], preds, meta_eval["baseline_pred"])
            print(
                f"  {name:22s} | MAE={m['mae']:.4f} (SN={m['sn_mae']:.4f}, "
                f"skill={100*m['mae_skill_vs_sn']:+.2f}%) | {dt:.1f}s"
            )

        del x_train, y_train, x_eval
        gc.collect()

        t0 = time.perf_counter()
        sm_preds, sm_rows, n_fb = train_predict_statsmodels(
            feat_path,
            fold,
            period=STL_PERIOD_HOURS,
            lookback_weeks=STL_LOOKBACK_WEEKS,
            max_workers=max_workers,
        )
        dt = time.perf_counter() - t0
        sm_train_seconds += dt
        sm_fallbacks_total += n_fb
        sm_param_rows.extend(sm_rows)
        meta_eval["pred_statsmodels_stl_arima"] = sm_preds
        m_sm = compute_metrics(meta_eval["actual_trips"], sm_preds, meta_eval["baseline_pred"])
        print(
            f"  {'statsmodels_stl_arima':22s} | MAE={m_sm['mae']:.4f} (SN={m_sm['sn_mae']:.4f}, "
            f"skill={100*m_sm['mae_skill_vs_sn']:+.2f}%) | fallbacks={n_fb} | {dt:.1f}s"
        )
        fold_frames.append(meta_eval)

    preds_df = pd.concat(fold_frames, ignore_index=True)
    preds_path = mod_path / "fold_predictions.parquet"
    preds_df.to_parquet(preds_path, index=False)

    model_cols = {
        BASELINE_NAME: "baseline_pred",
        "lgbm_poisson": "pred_lgbm_poisson",
        "lgbm_l1": "pred_lgbm_l1",
        "statsmodels_stl_arima": "pred_statsmodels_stl_arima",
    }
    folds_df, summary_df, seg_df = build_comparison_tables(preds_df, model_cols)

    folds_csv = out_path / "model_comparison_folds.csv"
    summary_csv = out_path / "model_comparison_summary.csv"
    seg_csv = out_path / "model_comparison_by_segment.csv"
    folds_df.to_csv(folds_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    seg_df.to_csv(seg_csv, index=False)

    feature_list_path = mod_path / "feature_list.json"
    feature_list_path.write_text(json.dumps(list(FEATURE_COLS), indent=2), encoding="utf-8")

    sm_params_path = mod_path / "statsmodels_ar1_params.csv"
    pd.DataFrame(sm_param_rows).to_csv(sm_params_path, index=False)

    common_params: dict[str, Any] = {
        "horizon_hours": HORIZON_HOURS,
        "n_folds": len(folds),
        "folds": ",".join(f.fold_id for f in folds),
        "data_version": data_version,
        "data_sha256_12": data_sha,
        "total_rows": int(total_rows),
        "total_trips": int(total_trips),
        "random_seed": seed,
        "git_sha": git_sha,
    }

    run_ids: dict[str, str] = {}
    for name, obj in (("lgbm_poisson", "poisson"), ("lgbm_l1", "regression_l1")):
        model_file = mod_path / f"{name}_{folds[-1].fold_id}.txt"
        lgbm_last_models[name].booster_.save_model(str(model_file))
        run_ids[name] = _log_model_run(
            model_name=name,
            model_family="gradient_boosting",
            params={
                **common_params,
                "model_name": name,
                "objective": obj,
                "n_estimators": 400,
                "learning_rate": 0.05,
                "num_leaves": 63,
                "min_child_samples": 50,
                "n_features": len(FEATURE_COLS),
                "train_seconds": round(lgbm_train_seconds[name], 2),
            },
            folds_df=folds_df,
            summary_df=summary_df,
            artifacts=[model_file, feature_list_path, folds_csv, summary_csv, seg_csv],
            experiment_name=experiment_name,
            tracking_uri=tracking_uri,
        )

    sm_meta_path = mod_path / "statsmodels_config.json"
    sm_meta_path.write_text(
        json.dumps(
            {
                "model_name": "statsmodels_stl_arima",
                "decomposition": "STL",
                "period": STL_PERIOD_HOURS,
                "seasonal": 7,
                "robust": True,
                "forecast_model": "ARIMA(1,0,0)",
                "lookback_weeks": STL_LOOKBACK_WEEKS,
                "total_zone_fold_fallbacks": sm_fallbacks_total,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    run_ids["statsmodels_stl_arima"] = _log_model_run(
        model_name="statsmodels_stl_arima",
        model_family="statistical_time_series",
        params={
            **common_params,
            "model_name": "statsmodels_stl_arima",
            "stl_period": STL_PERIOD_HOURS,
            "stl_seasonal": 7,
            "stl_robust": True,
            "arima_order": "(1,0,0)",
            "lookback_weeks": STL_LOOKBACK_WEEKS,
            "n_fallbacks_total": sm_fallbacks_total,
            "train_seconds": round(sm_train_seconds, 2),
        },
        folds_df=folds_df,
        summary_df=summary_df,
        artifacts=[sm_params_path, sm_meta_path, folds_csv, summary_csv, seg_csv],
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
    )

    elapsed = time.perf_counter() - t_start
    print(f"\n=== Overall Model Comparison (4 folds, {elapsed:.1f}s total) ===")
    print(
        summary_df[
            [
                "model_name",
                "mae",
                "rmse",
                "wape",
                "bias",
                "sn_mae",
                "mae_skill_pct_vs_sn",
                "beats_sn",
            ]
        ].to_string(index=False)
    )
    print(f"\nWrote: {folds_csv}, {summary_csv}, {seg_csv}")
    print(f"Wrote predictions: {preds_path}")
    print(f"MLflow run IDs: {run_ids}")
    return folds_df, summary_df, seg_df, run_ids


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description="Train LightGBM & statsmodels and compare vs baseline")
    ap.add_argument("--features", default=str(FEATURES_PATH), help="path to hourly_features.parquet")
    ap.add_argument("--out-dir", default=str(REPORTS_TABLES_DIR), help="directory for CSV tables")
    ap.add_argument("--models-dir", default=str(MODELS_DIR), help="directory for model artifacts")
    ap.add_argument("--experiment", default=MLFLOW_EXPERIMENT, help="MLflow experiment name")
    ap.add_argument("--tracking-uri", default=None, help="optional MLflow tracking URI override")
    ap.add_argument("--seed", type=int, default=RANDOM_SEED, help="fixed random seed")
    ap.add_argument("--workers", type=int, default=8, help="worker processes for statsmodels")
    args = ap.parse_args()

    run_comparison(
        features_parquet=args.features,
        folds=DEFAULT_FOLDS,
        out_dir=args.out_dir,
        models_dir=args.models_dir,
        seed=args.seed,
        experiment_name=args.experiment,
        tracking_uri=args.tracking_uri,
        max_workers=args.workers,
    )


if __name__ == "__main__":
    main()

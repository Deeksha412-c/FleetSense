"""Seasonal-naive (same hour last week) baseline evaluation and MLflow logging.

Computes ``lag(trips, 168)`` per zone on the hourly demand spine, verifies that
the first week (168 hours) has no value, evaluates across the rolling-origin
folds (overall, excluding special zones 264/265, by zone_tier, and by hour_band),
writes CSV score tables, and logs one MLflow run (PRD FR-2.02, FR-2.04, FR-2.05).
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import random
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb
import mlflow
import numpy as np
import pandas as pd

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

LAG_HOURS = 168
HORIZON_HOURS = 168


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


def add_seasonal_naive_prediction(
    con: duckdb.DuckDBPyConnection,
    source_table: str,
    target_table: str = "_sn_preds",
) -> str:
    """Copy demand from exactly 168 hours earlier per zone (NULL during the first week)."""
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {target_table} AS
        SELECT
            s.zone_id,
            s.pickup_hour,
            hour(s.pickup_hour) AS hour,
            s.trips::DOUBLE AS actual_trips,
            lag(s.trips, {LAG_HOURS}) OVER (
                PARTITION BY s.zone_id ORDER BY s.pickup_hour
            )::DOUBLE AS seasonal_naive_raw
        FROM {source_table} s
        ORDER BY s.zone_id, s.pickup_hour
        """
    )
    return target_table


def count_first_week_non_null(con: duckdb.DuckDBPyConnection, pred_table: str) -> int:
    """Return how many rows in the first 168 hours have a non-null seasonal-naive value."""
    return int(
        con.execute(
            f"""
            WITH first_ts AS (SELECT min(pickup_hour) AS t0 FROM {pred_table})
            SELECT count(p.seasonal_naive_raw)
            FROM {pred_table} p
            CROSS JOIN first_ts f
            WHERE p.pickup_hour < f.t0 + INTERVAL {LAG_HOURS} HOUR
            """
        ).fetchone()[0]
    )


def score_predictions(
    con: duckdb.DuckDBPyConnection,
    pred_table: str,
    where_sql: str = "1 = 1",
    params: Sequence[Any] = (),
) -> dict[str, float | int | None]:
    """Compute MAE, RMSE, WAPE, and bias on non-null clipped predictions."""
    row = con.execute(
        f"""
        SELECT
            count(*)::BIGINT AS n_rows,
            coalesce(sum(actual_trips), 0.0) AS total_actual,
            coalesce(sum(greatest(0.0, seasonal_naive_raw)), 0.0) AS total_pred,
            avg(abs(greatest(0.0, seasonal_naive_raw) - actual_trips)) AS mae,
            sqrt(avg(pow(greatest(0.0, seasonal_naive_raw) - actual_trips, 2))) AS rmse,
            sum(abs(greatest(0.0, seasonal_naive_raw) - actual_trips)) AS sum_abs_err,
            avg(greatest(0.0, seasonal_naive_raw) - actual_trips) AS bias
        FROM {pred_table}
        WHERE seasonal_naive_raw IS NOT NULL AND ({where_sql})
        """,
        list(params),
    ).fetchone()

    n_rows, total_actual, total_pred, mae, rmse, sum_abs_err, bias = row
    if n_rows == 0:
        raise ValueError("No scored rows matched the prediction filter")
    wape = (sum_abs_err / total_actual) if total_actual > 0 else None
    return {
        "n_rows": int(n_rows),
        "total_actual": float(total_actual),
        "total_pred": float(total_pred),
        "mae": float(mae),
        "rmse": float(rmse),
        "wape": float(wape) if wape is not None else None,
        "bias": float(bias),
    }


def evaluate_seasonal_naive(
    features_parquet: Path | str,
    folds: Sequence[Fold] = DEFAULT_FOLDS,
    out_dir: Path | str = REPORTS_TABLES_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Score the seasonal-naive baseline across all rolling-origin folds and write CSV tables."""
    feat_path = Path(features_parquet)
    if not feat_path.exists():
        raise FileNotFoundError(f"Missing feature table: {feat_path}; run `make features` first.")

    con = duckdb.connect()
    try:
        con.execute(
            "CREATE TEMP TABLE _sn_input AS "
            "SELECT zone_id, pickup_hour, trips FROM read_parquet(?)",
            [str(feat_path)],
        )
        add_seasonal_naive_prediction(con, "_sn_input", "_sn_preds")
        first_week_non_null = count_first_week_non_null(con, "_sn_preds")
        if first_week_non_null != 0:
            raise AssertionError(
                f"Expected 0 non-null seasonal-naive values in first week, got {first_week_non_null}"
            )

        data_meta = con.execute(
            "SELECT min(pickup_hour), max(pickup_hour), count(*), count(DISTINCT zone_id), "
            "sum(trips)::BIGINT FROM _sn_input"
        ).fetchone()
        special_sql = ", ".join(str(z) for z in SPECIAL_ZONE_IDS)
        band_sql = hour_band_sql("p.hour")

        fold_rows: list[dict[str, Any]] = []
        segment_rows: list[dict[str, Any]] = []
        all_eval_parts: list[str] = []

        for fold in folds:
            tier_tbl = assign_zone_tiers(con, "_sn_input", fold.origin, f"_tiers_{fold.fold_id}")
            eval_tbl = f"_eval_{fold.fold_id}"
            con.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE {eval_tbl} AS
                SELECT
                    ? AS fold_id,
                    p.zone_id,
                    p.pickup_hour,
                    p.hour,
                    {band_sql} AS hour_band,
                    t.zone_tier,
                    p.actual_trips,
                    p.seasonal_naive_raw
                FROM _sn_preds p
                JOIN {tier_tbl} t USING (zone_id)
                WHERE p.pickup_hour BETWEEN CAST(? AS TIMESTAMP) AND CAST(? AS TIMESTAMP)
                """,
                [fold.fold_id, fold.eval_start, fold.eval_end],
            )
            missing_preds = con.execute(
                f"SELECT count(*) FROM {eval_tbl} WHERE seasonal_naive_raw IS NULL"
            ).fetchone()[0]
            if missing_preds != 0:
                raise AssertionError(
                    f"Fold {fold.fold_id} has {missing_preds} NULL seasonal-naive predictions"
                )

            overall = score_predictions(con, eval_tbl)
            excl_special = score_predictions(
                con, eval_tbl, f"zone_id NOT IN ({special_sql})"
            )
            fold_rows.append(
                {
                    "fold_id": fold.fold_id,
                    "origin": fold.origin.isoformat(),
                    "eval_start": fold.eval_start.isoformat(),
                    "eval_end": fold.eval_end.isoformat(),
                    "n_rows": overall["n_rows"],
                    "total_actual": round(overall["total_actual"], 2),
                    "total_pred": round(overall["total_pred"], 2),
                    "mae": overall["mae"],
                    "rmse": overall["rmse"],
                    "wape": overall["wape"],
                    "bias": overall["bias"],
                    "mae_excl_special": excl_special["mae"],
                    "note": fold.note,
                }
            )
            all_eval_parts.append(f"SELECT * FROM {eval_tbl}")

            for seg_col in ("zone_tier", "hour_band"):
                seg_values = [
                    r[0]
                    for r in con.execute(
                        f"SELECT DISTINCT {seg_col} FROM {eval_tbl} ORDER BY 1"
                    ).fetchall()
                ]
                for val in seg_values:
                    m = score_predictions(con, eval_tbl, f"{seg_col} = ?", [val])
                    segment_rows.append(
                        {
                            "fold_id": fold.fold_id,
                            "segment_type": seg_col,
                            "segment": val,
                            "n_rows": m["n_rows"],
                            "total_actual": round(m["total_actual"], 2),
                            "mae": m["mae"],
                            "rmse": m["rmse"],
                            "wape": m["wape"],
                            "bias": m["bias"],
                        }
                    )

        con.execute("CREATE OR REPLACE TEMP TABLE _eval_all AS " + " UNION ALL ".join(all_eval_parts))
        agg_all = score_predictions(con, "_eval_all")
        agg_excl = score_predictions(con, "_eval_all", f"zone_id NOT IN ({special_sql})")
    finally:
        con.close()

    folds_df = pd.DataFrame(fold_rows)
    segments_df = pd.DataFrame(segment_rows)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    folds_csv = out_path / "seasonal_naive_folds.csv"
    segments_csv = out_path / "seasonal_naive_by_segment.csv"
    folds_df.to_csv(folds_csv, index=False)
    segments_df.to_csv(segments_csv, index=False)

    min_ts, max_ts, total_rows, n_zones, total_trips = data_meta
    summary: dict[str, Any] = {
        "data_version": f"tlc-yellow-{min_ts.strftime('%Y-%m')}..{max_ts.strftime('%Y-%m')}",
        "data_sha256_12": _file_sha256_prefix(feat_path),
        "features_path": str(feat_path),
        "total_rows": int(total_rows),
        "n_zones": int(n_zones),
        "total_trips": int(total_trips),
        "first_week_non_null_count": first_week_non_null,
        "overall": agg_all,
        "overall_excl_special": agg_excl,
        "folds_csv": str(folds_csv),
        "segments_csv": str(segments_csv),
    }
    return folds_df, segments_df, summary


def log_baseline_to_mlflow(
    folds_df: pd.DataFrame,
    summary: dict[str, Any],
    seed: int = RANDOM_SEED,
    experiment_name: str = MLFLOW_EXPERIMENT,
    tracking_uri: str | None = None,
    run_name: str = "baseline_seasonal_naive",
) -> str:
    """Log exactly one baseline run with params, data version, seed, metrics, and CSV tables."""
    random.seed(seed)
    np.random.seed(seed)

    uri = tracking_uri if tracking_uri is not None else (MLFLOW_TRACKING_URI or None)
    if uri:
        mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "phase": "2",
                "baseline": "true",
                "prd_ref": "FR-2.02",
            }
        )
        mlflow.log_params(
            {
                "model_family": "baseline",
                "model_name": "seasonal_naive_168h",
                "lag_hours": LAG_HOURS,
                "horizon_hours": HORIZON_HOURS,
                "n_folds": len(folds_df),
                "folds": ",".join(folds_df["fold_id"].tolist()),
                "data_version": summary["data_version"],
                "data_sha256_12": summary["data_sha256_12"],
                "features_path": summary["features_path"],
                "n_zones": summary["n_zones"],
                "total_rows": summary["total_rows"],
                "total_trips": summary["total_trips"],
                "first_week_non_null_count": summary["first_week_non_null_count"],
                "random_seed": seed,
                "git_sha": _git_sha(),
            }
        )

        metrics: dict[str, float] = {
            "mae": float(summary["overall"]["mae"]),
            "rmse": float(summary["overall"]["rmse"]),
            "bias": float(summary["overall"]["bias"]),
            "mae_excl_special": float(summary["overall_excl_special"]["mae"]),
            "rmse_excl_special": float(summary["overall_excl_special"]["rmse"]),
        }
        if summary["overall"]["wape"] is not None:
            metrics["wape"] = float(summary["overall"]["wape"])

        for rec in folds_df.to_dict(orient="records"):
            fid = rec["fold_id"]
            metrics[f"{fid}_mae"] = float(rec["mae"])
            metrics[f"{fid}_rmse"] = float(rec["rmse"])
            metrics[f"{fid}_bias"] = float(rec["bias"])
            metrics[f"{fid}_mae_excl_special"] = float(rec["mae_excl_special"])
            if rec["wape"] is not None and not (
                isinstance(rec["wape"], float) and math.isnan(rec["wape"])
            ):
                metrics[f"{fid}_wape"] = float(rec["wape"])

        mlflow.log_metrics(metrics)
        mlflow.log_artifact(summary["folds_csv"], artifact_path="tables")
        mlflow.log_artifact(summary["segments_csv"], artifact_path="tables")
        return run.info.run_id


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description="Score seasonal-naive baseline and log to MLflow")
    ap.add_argument("--features", default=str(FEATURES_PATH), help="path to hourly_features.parquet")
    ap.add_argument("--out-dir", default=str(REPORTS_TABLES_DIR), help="directory for CSV tables")
    ap.add_argument("--experiment", default=MLFLOW_EXPERIMENT, help="MLflow experiment name")
    ap.add_argument("--tracking-uri", default=None, help="optional MLflow tracking URI override")
    ap.add_argument("--seed", type=int, default=RANDOM_SEED, help="fixed random seed to record")
    args = ap.parse_args()

    folds_df, _, summary = evaluate_seasonal_naive(
        features_parquet=args.features,
        folds=DEFAULT_FOLDS,
        out_dir=args.out_dir,
    )
    run_id = log_baseline_to_mlflow(
        folds_df=folds_df,
        summary=summary,
        seed=args.seed,
        experiment_name=args.experiment,
        tracking_uri=args.tracking_uri,
    )

    print("Seasonal-naive (lag_168h) rolling-origin scores:")
    print(
        folds_df[["fold_id", "eval_start", "eval_end", "mae", "rmse", "wape", "bias", "mae_excl_special"]]
        .to_string(index=False)
    )
    ov = summary["overall"]
    wape_str = f"{ov['wape']:.4f}" if ov["wape"] is not None else "n/a"
    print(
        f"\nOverall (all folds) | MAE: {ov['mae']:.4f} | RMSE: {ov['rmse']:.4f} | "
        f"WAPE: {wape_str} | Bias: {ov['bias']:.4f} | "
        f"MAE excl. 264/265: {summary['overall_excl_special']['mae']:.4f}"
    )
    print(f"First-week non-null check: {summary['first_week_non_null_count']} (expected 0)")
    print(f"Wrote: {summary['folds_csv']} and {summary['segments_csv']}")
    print(f"MLflow experiment: {args.experiment} | run_id: {run_id}")


if __name__ == "__main__":
    main()

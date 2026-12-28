"""Courier district mapping, DuckDB dimension tables, and district-level forecast rollups.

Maps all 265 TLC taxi zones into 11 operational courier districts (5 Manhattan
districts, 4 outer boroughs, Airports, and Unknown/Outside NYC) so shift leads
can plan in districts while analysts keep full zone-level granularity.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from fleetsense.config import DB_PATH, REPORTS_TABLES_DIR
from fleetsense.train import BASELINE_NAME, compute_metrics

log = logging.getLogger("fleetsense")

DISTRICT_MAP_PATH = Path(__file__).resolve().parent / "reference" / "zone_districts.csv"
FOLD_PREDICTIONS_PATH = Path("data/models/fold_predictions.parquet")


def load_district_mapping(path: Path | str = DISTRICT_MAP_PATH) -> pd.DataFrame:
    """Load and validate the 265-zone courier district mapping table."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing district mapping CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {
        "zone_id",
        "borough",
        "zone",
        "service_zone",
        "district_id",
        "district_name",
        "district_group",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"District mapping missing columns: {sorted(missing)}")
    if df["zone_id"].duplicated().any():
        dups = df.loc[df["zone_id"].duplicated(), "zone_id"].tolist()
        raise ValueError(f"Duplicate zone_id entries in district mapping: {dups}")
    if df[["zone_id", "district_id", "district_name"]].isna().any().any():
        raise ValueError("District mapping contains null zone_id, district_id, or district_name")
    df["zone_id"] = df["zone_id"].astype(int)
    return df.sort_values("zone_id").reset_index(drop=True)


def materialize_district_tables(
    db_path: Path | str = DB_PATH,
    mapping_path: Path | str = DISTRICT_MAP_PATH,
) -> dict[str, int]:
    """Create ``zone_district_map`` and ``dim_districts`` tables inside DuckDB."""
    mapping = load_district_mapping(mapping_path)
    con = duckdb.connect(str(db_path))
    try:
        dim_zones_ids = {
            int(r[0]) for r in con.execute("SELECT zone_id FROM dim_zones").fetchall()
        }
        mapped_ids = set(mapping["zone_id"].tolist())
        unmapped = sorted(dim_zones_ids - mapped_ids)
        extra = sorted(mapped_ids - dim_zones_ids)
        if unmapped or extra:
            raise ValueError(
                f"District mapping mismatch vs dim_zones: unmapped={unmapped}, extra={extra}"
            )

        con.register("_dist_map_df", mapping)
        con.execute(
            """
            CREATE OR REPLACE TABLE zone_district_map AS
            SELECT
                CAST(zone_id AS INTEGER) AS zone_id,
                borough,
                zone,
                service_zone,
                district_id,
                district_name,
                district_group
            FROM _dist_map_df
            ORDER BY zone_id
            """
        )
        con.execute(
            """
            CREATE OR REPLACE TABLE dim_districts AS
            SELECT
                district_id,
                district_name,
                district_group,
                count(*)::INTEGER AS n_zones,
                list(zone_id ORDER BY zone_id) AS zone_ids
            FROM zone_district_map
            GROUP BY district_id, district_name, district_group
            ORDER BY district_id
            """
        )
        n_zones = int(con.execute("SELECT count(*) FROM zone_district_map").fetchone()[0])
        n_districts = int(con.execute("SELECT count(*) FROM dim_districts").fetchone()[0])
        return {"n_zones": n_zones, "n_districts": n_districts}
    finally:
        con.close()


def rollup_zone_forecasts_to_districts(
    zone_df: pd.DataFrame,
    mapping_df: pd.DataFrame,
    value_cols: Sequence[str] = ("predicted_trips", "baseline_trips"),
    time_cols: Sequence[str] = ("pickup_hour",),
) -> pd.DataFrame:
    """Sum zone-level forecasts (and optional actuals) up to courier districts."""
    missing_vals = [c for c in value_cols if c not in zone_df.columns]
    if missing_vals:
        raise ValueError(f"zone_df missing value columns: {missing_vals}")

    merged = zone_df.merge(
        mapping_df[["zone_id", "district_id", "district_name", "district_group"]],
        on="zone_id",
        how="left",
        validate="many_to_one",
    )
    if merged["district_id"].isna().any():
        bad = sorted(merged.loc[merged["district_id"].isna(), "zone_id"].unique().tolist())
        raise ValueError(f"Unmapped zone_id(s) cannot roll up to districts: {bad}")

    group_cols = ["district_id", "district_name", "district_group", *time_cols]
    agg_spec: dict[str, Any] = {col: (col, "sum") for col in value_cols}
    agg_spec["n_zones"] = ("zone_id", "nunique")
    out = merged.groupby(group_cols, as_index=False, sort=True).agg(**agg_spec)
    return out


def evaluate_district_forecasts(
    fold_predictions_path: Path | str = FOLD_PREDICTIONS_PATH,
    mapping_path: Path | str = DISTRICT_MAP_PATH,
    out_dir: Path | str = REPORTS_TABLES_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Roll zone-level backtest predictions up to districts and score vs seasonal-naive."""
    preds_df = pd.read_parquet(fold_predictions_path)
    mapping_df = load_district_mapping(mapping_path)

    pred_cols = [
        c for c in ("baseline_pred", "pred_lgbm_poisson", "pred_lgbm_l1", "pred_statsmodels_stl_arima")
        if c in preds_df.columns
    ]
    rolled = rollup_zone_forecasts_to_districts(
        preds_df,
        mapping_df,
        value_cols=("actual_trips", *pred_cols),
        time_cols=("fold_id", "pickup_hour"),
    )

    model_map = {
        BASELINE_NAME: "baseline_pred",
        "lgbm_poisson": "pred_lgbm_poisson",
        "lgbm_l1": "pred_lgbm_l1",
        "statsmodels_stl_arima": "pred_statsmodels_stl_arima",
    }
    present_models = {k: v for k, v in model_map.items() if v in rolled.columns}

    overall_rows: list[dict[str, Any]] = []
    district_rows: list[dict[str, Any]] = []
    y_all = rolled["actual_trips"].to_numpy(dtype=np.float64)
    sn_all = rolled["baseline_pred"].to_numpy(dtype=np.float64)

    for model_name, col in present_models.items():
        m = compute_metrics(y_all, rolled[col].to_numpy(dtype=np.float64), sn_all)
        overall_rows.append(
            {
                "model_name": model_name,
                "level": "district",
                "n_rows": m["n_rows"],
                "mae": m["mae"],
                "rmse": m["rmse"],
                "wape": m["wape"],
                "bias": m["bias"],
                "sn_mae": m["sn_mae"],
                "mae_skill_pct_vs_sn": (
                    100.0 * m["mae_skill_vs_sn"] if m["mae_skill_vs_sn"] is not None else None
                ),
                "beats_sn": bool(m["mae"] < m["sn_mae"]) if model_name != BASELINE_NAME else False,
            }
        )

        for (did, dname), ddf in rolled.groupby(["district_id", "district_name"], sort=True):
            dm = compute_metrics(
                ddf["actual_trips"].to_numpy(dtype=np.float64),
                ddf[col].to_numpy(dtype=np.float64),
                ddf["baseline_pred"].to_numpy(dtype=np.float64),
            )
            district_rows.append(
                {
                    "model_name": model_name,
                    "district_id": did,
                    "district_name": dname,
                    "n_zones": int(ddf["n_zones"].iloc[0]),
                    "n_rows": dm["n_rows"],
                    "total_actual": round(dm["total_actual"], 2),
                    "mae": dm["mae"],
                    "rmse": dm["rmse"],
                    "wape": dm["wape"],
                    "bias": dm["bias"],
                    "sn_mae": dm["sn_mae"],
                    "mae_skill_pct_vs_sn": (
                        100.0 * dm["mae_skill_vs_sn"] if dm["mae_skill_vs_sn"] is not None else None
                    ),
                    "beats_sn": (
                        bool(dm["mae"] < dm["sn_mae"]) if model_name != BASELINE_NAME else False
                    ),
                }
            )

    overall_df = pd.DataFrame(overall_rows)
    by_district_df = pd.DataFrame(district_rows)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    overall_df.to_csv(out_path / "district_forecast_summary.csv", index=False)
    by_district_df.to_csv(out_path / "district_forecast_eval.csv", index=False)
    return overall_df, by_district_df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description="Build district tables and district forecast eval")
    ap.add_argument("--db", default=str(DB_PATH))
    ap.add_argument("--mapping", default=str(DISTRICT_MAP_PATH))
    ap.add_argument("--predictions", default=str(FOLD_PREDICTIONS_PATH))
    ap.add_argument("--out-dir", default=str(REPORTS_TABLES_DIR))
    args = ap.parse_args()

    stats = materialize_district_tables(args.db, args.mapping)
    print(f"Materialized DuckDB tables: zone_district_map ({stats['n_zones']} zones), "
          f"dim_districts ({stats['n_districts']} districts)")

    overall_df, by_dist_df = evaluate_district_forecasts(args.predictions, args.mapping, args.out_dir)
    print("\nDistrict-level rolled-up forecast summary (4 folds):")
    print(
        overall_df[["model_name", "mae", "rmse", "wape", "bias", "mae_skill_pct_vs_sn", "beats_sn"]]
        .to_string(index=False)
    )
    lgbm_dist = by_dist_df[by_dist_df["model_name"] == "lgbm_l1"]
    print("\nlgbm_l1 by courier district:")
    print(
        lgbm_dist[["district_id", "n_zones", "mae", "sn_mae", "wape", "mae_skill_pct_vs_sn", "beats_sn"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

"""Compact serving cache and sub-10ms in-memory inference for the champion model.

Builds ``data/serving/`` (git-ignored under ``/data/``) containing:
- ``recent_history.parquet``: last 92 days (Oct-Dec 2025) of zone-hour trips
- ``metadata.json``: model metadata, MLflow run ID, categorical vocabularies,
  fold-scoped ``zone_tier`` fit strictly on ``<= 2025-11-30 23:00``
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from fleetsense.config import FEATURES_PATH
from fleetsense.districts import DISTRICT_MAP_PATH, load_district_mapping
from fleetsense.features import (
    AIRPORT_ZONE_IDS,
    TREND_RATIO_CLIP,
    get_us_dst_dates,
    get_us_public_holidays,
)
from fleetsense.shifts import (
    SHIFT_INTERVALS_PATH,
    SHIFT_LABELS,
    assign_shift_id,
    lookup_quantile,
)
from fleetsense.splits import assign_zone_tiers
from fleetsense.train import CATEGORICAL_COLS, FEATURE_COLS

SERVING_DIR = Path("data/serving")
CHAMPION_MODEL_PATH = Path("data/models/lgbm_l1_fold_4.txt")
CHAMPION_RUN_ID = "cf4273279cd14b5090ad681e7ca55516"
CHAMPION_MODEL_NAME = "lgbm_l1"
CHAMPION_TRAINED_THROUGH = datetime(2025, 11, 30, 23, 0)
HISTORY_DAYS = 92  # Covers Oct-Dec 2025 so both Nov 30 and Dec 31 origins work
MIN_HISTORY_HOURS = 840
SPECIAL_ZONES = {264, 265}


def build_serving_bundle(
    features_parquet: Path | str = FEATURES_PATH,
    model_path: Path | str = CHAMPION_MODEL_PATH,
    serving_dir: Path | str = SERVING_DIR,
    trained_through: datetime = CHAMPION_TRAINED_THROUGH,
    history_days: int = HISTORY_DAYS,
    mlflow_run_id: str = CHAMPION_RUN_ID,
    model_name: str = CHAMPION_MODEL_NAME,
) -> Path:
    """Export compact recent history and categorical/tier metadata for fast API serving."""
    out_dir = Path(serving_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_path = Path(features_parquet)
    mod_path = Path(model_path)
    if not mod_path.exists():
        raise FileNotFoundError(f"Missing model file: {mod_path}")

    con = duckdb.connect()
    try:
        con.execute(
            "CREATE TEMP TABLE _feat AS SELECT * FROM read_parquet(?)",
            [str(feat_path)],
        )
        assign_zone_tiers(con, "_feat", trained_through, "_tiers")
        min_ts, max_ts, total_trips = con.execute(
            "SELECT min(pickup_hour), max(pickup_hour), sum(trips)::BIGINT FROM _feat"
        ).fetchone()

        hist_start = max_ts - timedelta(hours=history_days * 24 - 1)
        hist_path = out_dir / "recent_history.parquet"
        con.execute(
            f"""
            COPY (
                SELECT zone_id, pickup_hour, trips::INTEGER AS trips
                FROM _feat
                WHERE pickup_hour >= CAST(? AS TIMESTAMP)
                ORDER BY zone_id, pickup_hour
            ) TO '{hist_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """,
            [hist_start],
        )

        # Fit categorical vocabularies strictly on <= trained_through
        zone_meta_df = con.execute(
            """
            SELECT DISTINCT f.zone_id, f.borough, f.service_zone, f.is_airport, t.zone_tier
            FROM _feat f
            JOIN _tiers t USING (zone_id)
            WHERE f.pickup_hour <= CAST(? AS TIMESTAMP)
            ORDER BY f.zone_id
            """,
            [trained_through],
        ).df()

        # Also identify zones with zero trips strictly <= trained_through (for warnings)
        zero_zones = [
            int(r[0])
            for r in con.execute(
                """
                SELECT zone_id
                FROM _feat
                WHERE pickup_hour <= CAST(? AS TIMESTAMP)
                GROUP BY zone_id
                HAVING sum(trips) = 0
                ORDER BY zone_id
                """,
                [trained_through],
            ).fetchall()
        ]
    finally:
        con.close()

    cat_vocabs = {
        col: sorted(zone_meta_df[col].dropna().unique().tolist())
        for col in CATEGORICAL_COLS
    }
    meta: dict[str, Any] = {
        "api_version": "2.0.0",
        "model_name": model_name,
        "model_version": "v2.0.0",
        "mlflow_run_id": mlflow_run_id,
        "model_path": mod_path.as_posix(),
        "data_version": f"tlc-yellow-{min_ts.strftime('%Y-%m')}..{max_ts.strftime('%Y-%m')}",
        "total_trips": int(total_trips),
        "trained_through": trained_through.isoformat(),
        "history_start": hist_start.isoformat(),
        "default_origin": max_ts.isoformat(),
        "timezone": "America/New_York",
        "feature_cols": list(FEATURE_COLS),
        "categorical_vocabs": cat_vocabs,
        "zone_tiers": {
            str(int(r["zone_id"])): str(r["zone_tier"])
            for r in zone_meta_df.to_dict(orient="records")
        },
        "zero_trip_zones": zero_zones,
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


class ForecastEngine:
    """In-memory forecasting engine loading champion booster, history, and district map."""

    def __init__(
        self,
        serving_dir: Path | str = SERVING_DIR,
        district_map_path: Path | str = DISTRICT_MAP_PATH,
    ) -> None:
        sdir = Path(serving_dir)
        self.meta: dict[str, Any] = json.loads((sdir / "metadata.json").read_text(encoding="utf-8"))
        model_path_str = self.meta["model_path"].replace("\\", "/")
        self.booster = lgb.Booster(model_file=model_path_str)
        self.districts_df = load_district_mapping(district_map_path)
        self.zones_by_id: dict[int, dict[str, Any]] = {}
        self.district_zones: dict[str, list[int]] = {}
        self.district_meta: dict[str, dict[str, Any]] = {}
        self.zero_zones: set[int] = set(self.meta.get("zero_trip_zones", []))

        for rec in self.districts_df.to_dict(orient="records"):
            zid = int(rec["zone_id"])
            did = str(rec["district_id"])
            tier = self.meta["zone_tiers"].get(str(zid), "sparse")
            self.zones_by_id[zid] = {
                "zone_id": zid,
                "zone_name": str(rec["zone"]),
                "borough": str(rec["borough"]),
                "service_zone": str(rec["service_zone"]),
                "is_airport": 1 if zid in AIRPORT_ZONE_IDS else 0,
                "zone_tier": tier,
                "district_id": did,
                "district_name": str(rec["district_name"]),
                "district_group": str(rec["district_group"]),
            }
            self.district_zones.setdefault(did, []).append(zid)
            self.district_meta[did] = {
                "district_id": did,
                "district_name": str(rec["district_name"]),
                "district_group": str(rec["district_group"]),
            }
        for did in self.district_zones:
            self.district_zones[did].sort()

        self.cat_dtypes = {
            col: pd.CategoricalDtype(categories=self.meta["categorical_vocabs"][col])
            for col in CATEGORICAL_COLS
        }

        hist_df = pd.read_parquet(sdir / "recent_history.parquet")
        self.history_start = pd.Timestamp(hist_df["pickup_hour"].min())
        self.default_origin = pd.Timestamp(hist_df["pickup_hour"].max())
        n_hours = int((self.default_origin - self.history_start).total_seconds() // 3600) + 1
        self.n_hours = n_hours
        self.history_by_zone: dict[int, np.ndarray] = {}
        for zid, g in hist_df.groupby("zone_id", sort=True):
            arr = g.sort_values("pickup_hour")["trips"].to_numpy(dtype=np.float64)
            if len(arr) != n_hours:
                raise ValueError(f"Zone {zid} history length {len(arr)} != expected {n_hours}")
            self.history_by_zone[int(zid)] = arr

        # Precompute holiday and DST lookup sets spanning history and future forecast window
        min_d = (self.history_start - timedelta(days=10)).date()
        max_d = (self.default_origin + timedelta(days=30)).date()
        self.holiday_dates: set[date] = set(get_us_public_holidays(min_d, max_d))
        self.dst_spring, self.dst_fall = get_us_dst_dates(min_d.year, max_d.year)
        # Bounded cache of full-city forecasts keyed by (origin_iso, horizon_hours)
        # Pre-warmed for default_origin (168h) so API serving hits << 300 ms p95 (NFR-05).
        self._forecast_cache: dict[
            tuple[str, int], dict[int, tuple[np.ndarray, np.ndarray, list[pd.Timestamp]]]
        ] = {}
        self._district_cache: dict[tuple[str, int, str], tuple[np.ndarray, np.ndarray, list[pd.Timestamp]]] = {}
        self.shift_bundle: dict[str, Any] | None = None
        intervals_file = sdir / Path(SHIFT_INTERVALS_PATH).name
        if intervals_file.exists():
            self.shift_bundle = json.loads(intervals_file.read_text(encoding="utf-8"))
        self._warm_cache(self.default_origin, 168)

    def _warm_cache(
        self, origin: pd.Timestamp, horizon_hours: int
    ) -> dict[int, tuple[np.ndarray, np.ndarray, list[pd.Timestamp]]]:
        key = (origin.isoformat(), horizon_hours)
        if key in self._forecast_cache:
            return self._forecast_cache[key]
        all_zids = sorted(self.zones_by_id)
        batch = self.predict_zones_batch(all_zids, origin, horizon_hours)
        if len(self._forecast_cache) >= 8:
            oldest = next(iter(self._forecast_cache))
            if oldest != (self.default_origin.isoformat(), 168):
                del self._forecast_cache[oldest]
        self._forecast_cache[key] = batch
        for did, zids in self.district_zones.items():
            d_pred = np.zeros(horizon_hours, dtype=np.float64)
            d_base = np.zeros(horizon_hours, dtype=np.float64)
            times: list[pd.Timestamp] = []
            for zid in zids:
                p, b, times = batch[zid]
                d_pred += p
                d_base += b
            self._district_cache[(origin.isoformat(), horizon_hours, did)] = (d_pred, d_base, times)
        return batch

    def _get_horizon_batch(
        self, origin: pd.Timestamp, horizon_hours: int
    ) -> dict[int, tuple[np.ndarray, np.ndarray, list[pd.Timestamp]]]:
        # Reuse the precomputed 168h batch for any shorter horizon slice (identical features)
        full_key = (origin.isoformat(), 168)
        if horizon_hours <= 168 and full_key in self._forecast_cache:
            return self._forecast_cache[full_key]
        return self._warm_cache(origin, 168)

    def resolve_origin(self, origin_time: str | None) -> pd.Timestamp:
        if origin_time is None:
            return self.default_origin
        ts = pd.Timestamp(origin_time)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("America/New_York").tz_localize(None)
        if ts != ts.floor("h"):
            raise ValueError("origin_time must be hour-aligned (minutes/seconds = 0)")
        min_valid = self.history_start + timedelta(hours=MIN_HISTORY_HOURS - 1)
        if ts < min_valid or ts > self.default_origin:
            raise ValueError(
                f"origin_time must lie between {min_valid.isoformat()} and "
                f"{self.default_origin.isoformat()}"
            )
        return ts

    def zone_warnings(self, zone_id: int) -> list[str]:
        warnings: list[str] = []
        if zone_id in self.zero_zones:
            warnings.append(
                f"Zone {zone_id} had zero trips in the training window; forecast is low-confidence."
            )
        elif self.zones_by_id[zone_id]["zone_tier"] == "sparse":
            warnings.append(f"Zone {zone_id} is in the sparse volume tier; expect higher variance.")
        if zone_id in SPECIAL_ZONES:
            warnings.append(
                f"Zone {zone_id} is a special non-geographic TLC zone ({self.zones_by_id[zone_id]['zone_name']})."
            )
        return warnings

    def _build_zone_feature_frame(
        self, zone_id: int, origin: pd.Timestamp, horizon_hours: int
    ) -> tuple[pd.DataFrame, np.ndarray, list[pd.Timestamp]]:
        end_idx = int((origin - self.history_start).total_seconds() // 3600)
        start_idx = end_idx - (MIN_HISTORY_HOURS - 1)
        hist = self.history_by_zone[zone_id][start_idx : end_idx + 1]
        ext = np.concatenate([hist, np.zeros(horizon_hours, dtype=np.float64)])

        idx = np.arange(MIN_HISTORY_HOURS, MIN_HISTORY_HOURS + horizon_hours)
        lag_168 = ext[idx - 168]
        lag_336 = ext[idx - 336]
        lag_504 = ext[idx - 504]
        lag_672 = ext[idx - 672]
        lag_mat = np.vstack([lag_168, lag_336, lag_504, lag_672])

        same_mean = np.mean(lag_mat, axis=0)
        same_median = np.median(lag_mat, axis=0)
        same_std = np.std(lag_mat, axis=0, ddof=1)

        # Prefix sums for exact O(H) rolling windows ending strictly at idx - 168
        roll_24 = np.empty(horizon_hours, dtype=np.float64)
        roll_168 = np.empty(horizon_hours, dtype=np.float64)
        roll_std_168 = np.empty(horizon_hours, dtype=np.float64)
        roll_max_168 = np.empty(horizon_hours, dtype=np.float64)
        roll_672 = np.empty(horizon_hours, dtype=np.float64)
        for pos, k in enumerate(idx):
            end = k - 167  # exclusive slice bound -> inclusive index k - 168
            w24 = ext[k - 191 : end]
            w168 = ext[k - 335 : end]
            w672 = ext[k - 839 : end]
            roll_24[pos] = np.mean(w24)
            roll_168[pos] = np.mean(w168)
            roll_std_168[pos] = np.std(w168, ddof=1)
            roll_max_168[pos] = np.max(w168)
            roll_672[pos] = np.mean(w672)

        trend_ratio = np.minimum(TREND_RATIO_CLIP, (roll_168 + 1.0) / (roll_672 + 1.0))

        target_times = [origin + timedelta(hours=h) for h in range(1, horizon_hours + 1)]
        hours = np.array([ts.hour for ts in target_times], dtype=np.int8)
        dows = np.array([ts.day_of_week for ts in target_times], dtype=np.int8)
        is_weekend = (dows >= 5).astype(np.int8)
        dom = np.array([ts.day for ts in target_times], dtype=np.int8)
        months = np.array([ts.month for ts in target_times], dtype=np.int8)
        weeks = np.array([ts.isocalendar().week for ts in target_times], dtype=np.int8)
        dates = [ts.date() for ts in target_times]
        lag_dates = [(ts - timedelta(hours=168)).date() for ts in target_times]

        zinfo = self.zones_by_id[zone_id]
        data: dict[str, Any] = {
            "zone_id": pd.Categorical([zone_id] * horizon_hours, dtype=self.cat_dtypes["zone_id"]),
            "borough": pd.Categorical([zinfo["borough"]] * horizon_hours, dtype=self.cat_dtypes["borough"]),
            "service_zone": pd.Categorical(
                [zinfo["service_zone"]] * horizon_hours, dtype=self.cat_dtypes["service_zone"]
            ),
            "zone_tier": pd.Categorical(
                [zinfo["zone_tier"]] * horizon_hours, dtype=self.cat_dtypes["zone_tier"]
            ),
            "is_airport": np.full(horizon_hours, zinfo["is_airport"], dtype=np.int8),
            "hour": hours,
            "dayofweek": dows,
            "is_weekend": is_weekend,
            "day_of_month": dom,
            "month": months,
            "week_of_year": weeks,
            "hour_sin": np.sin(hours * (2.0 * math.pi / 24.0)).astype(np.float32),
            "hour_cos": np.cos(hours * (2.0 * math.pi / 24.0)).astype(np.float32),
            "dow_sin": np.sin(dows * (2.0 * math.pi / 7.0)).astype(np.float32),
            "dow_cos": np.cos(dows * (2.0 * math.pi / 7.0)).astype(np.float32),
            "is_dst_spring_forward": np.array([1 if d in self.dst_spring else 0 for d in dates], dtype=np.int8),
            "is_dst_fall_back": np.array([1 if d in self.dst_fall else 0 for d in dates], dtype=np.int8),
            "is_holiday": np.array([1 if d in self.holiday_dates else 0 for d in dates], dtype=np.int8),
            "is_holiday_eve": np.array(
                [1 if (d + timedelta(days=1)) in self.holiday_dates else 0 for d in dates], dtype=np.int8
            ),
            "is_day_after_holiday": np.array(
                [1 if (d - timedelta(days=1)) in self.holiday_dates else 0 for d in dates], dtype=np.int8
            ),
            "lag_168h_is_holiday": np.array(
                [1 if d in self.holiday_dates else 0 for d in lag_dates], dtype=np.int8
            ),
            "lag_168h": lag_168.astype(np.float32),
            "lag_336h": lag_336.astype(np.float32),
            "lag_504h": lag_504.astype(np.float32),
            "lag_672h": lag_672.astype(np.float32),
            "same_hod_dow_mean_4w": same_mean.astype(np.float32),
            "same_hod_dow_median_4w": same_median.astype(np.float32),
            "same_hod_dow_std_4w": same_std.astype(np.float32),
            "rolling_mean_24h_lag168": roll_24.astype(np.float32),
            "rolling_mean_168h_lag168": roll_168.astype(np.float32),
            "rolling_std_168h_lag168": roll_std_168.astype(np.float32),
            "rolling_max_168h_lag168": roll_max_168.astype(np.float32),
            "rolling_mean_672h_lag168": roll_672.astype(np.float32),
            "trend_ratio_1w_vs_4w": trend_ratio.astype(np.float32),
        }
        x_df = pd.DataFrame(data)[self.meta["feature_cols"]]
        baseline = np.clip(lag_168, 0.0, None)
        return x_df, baseline, target_times

    def predict_zones_batch(
        self,
        zone_ids: list[int],
        origin: pd.Timestamp,
        horizon_hours: int = 168,
    ) -> dict[int, tuple[np.ndarray, np.ndarray, list[pd.Timestamp]]]:
        """Batch-predict multiple zones in one booster call for low p95 latency."""
        frames: list[pd.DataFrame] = []
        baselines: list[np.ndarray] = []
        target_times: list[pd.Timestamp] = []
        for zid in zone_ids:
            x_df, base, times = self._build_zone_feature_frame(zid, origin, horizon_hours)
            frames.append(x_df)
            baselines.append(base)
            target_times = times

        big_x = pd.concat(frames, ignore_index=True)
        big_preds = np.clip(self.booster.predict(big_x).astype(np.float64), 0.0, None)
        out: dict[int, tuple[np.ndarray, np.ndarray, list[pd.Timestamp]]] = {}
        for i, zid in enumerate(zone_ids):
            sl = slice(i * horizon_hours, (i + 1) * horizon_hours)
            out[zid] = (big_preds[sl], baselines[i], target_times)
        return out

    def _build_shift_forecasts(
        self,
        times: list[pd.Timestamp],
        preds: np.ndarray,
        baseline: np.ndarray,
        group_val: str,
        is_district: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if self.shift_bundle is None:
            raise RuntimeError("Shift interval calibration bundle is not loaded.")
        cal = (
            self.shift_bundle["district_calibrator"]
            if is_district
            else self.shift_bundle["zone_calibrator"]
        )
        level = float(self.shift_bundle["interval_level"])
        # Group into complete calendar-aligned 4-hour shift blocks (S1..S6)
        buckets: dict[tuple[str, str], list[int]] = {}
        for idx, ts in enumerate(times):
            key = (ts.strftime("%Y-%m-%d"), assign_shift_id(ts.hour))
            buckets.setdefault(key, []).append(idx)

        shifts: list[dict[str, Any]] = []
        for (service_date, sid) in sorted(buckets):
            idxs = buckets[(service_date, sid)]
            if len(idxs) != 4:
                continue  # skip incomplete trailing partial block on custom horizon_hours
            p_sum = float(np.sum(preds[idxs]))
            b_sum = float(np.sum(baseline[idxs]))
            q_lo, q_hi = lookup_quantile(cal, group_val, sid)
            lo = max(0.0, p_sum + q_lo)
            hi = max(lo, p_sum + q_hi)
            start_ts = times[idxs[0]]
            end_ts = start_ts + timedelta(hours=4)
            shifts.append(
                {
                    "service_date": service_date,
                    "shift_id": sid,
                    "shift_label": SHIFT_LABELS[sid],
                    "shift_start": start_ts.isoformat(),
                    "shift_end": end_ts.isoformat(),
                    "predicted_trips": round(p_sum, 2),
                    "baseline_trips": round(b_sum, 2),
                    "interval_lower": round(lo, 2),
                    "interval_upper": round(hi, 2),
                    "interval_level": level,
                }
            )
        meta = {
            "level": level,
            "calibration_method": self.shift_bundle["calibration_method"],
            "calibration_folds": self.shift_bundle["calibration_folds"],
            "backtest_empirical_coverage_pct": (
                self.shift_bundle["backtest_district_coverage_pct"]
                if is_district
                else self.shift_bundle["backtest_zone_coverage_pct"]
            ),
        }
        return shifts, meta

    def predict_zone_shifts(
        self, zone_id: int, origin: pd.Timestamp, horizon_shifts: int = 42
    ) -> dict[str, Any]:
        horizon_hours = horizon_shifts * 4
        preds, baseline, times = self._get_horizon_batch(origin, horizon_hours)[zone_id]
        preds = preds[:horizon_hours]
        baseline = baseline[:horizon_hours]
        times = times[:horizon_hours]
        tier = self.zones_by_id[zone_id]["zone_tier"]
        shifts, interval_meta = self._build_shift_forecasts(
            times, preds, baseline, group_val=tier, is_district=False
        )
        return {
            **self.zones_by_id[zone_id],
            "forecast_origin": origin.isoformat(),
            "horizon_shifts": len(shifts),
            "timezone": self.meta["timezone"],
            "model_name": self.meta["model_name"],
            "model_version": self.meta["model_version"],
            "mlflow_run_id": self.meta["mlflow_run_id"],
            "data_version": self.meta["data_version"],
            "baseline_name": "seasonal_naive_168h",
            "prediction_interval": interval_meta,
            "shifts": shifts,
            "warnings": self.zone_warnings(zone_id),
        }

    def predict_district_shifts(
        self, district_id: str, origin: pd.Timestamp, horizon_shifts: int = 42
    ) -> dict[str, Any]:
        horizon_hours = horizon_shifts * 4
        self._get_horizon_batch(origin, horizon_hours)
        d_pred, d_base, times = self._district_cache[(origin.isoformat(), 168, district_id)]
        d_pred = d_pred[:horizon_hours]
        d_base = d_base[:horizon_hours]
        times = times[:horizon_hours]
        shifts, interval_meta = self._build_shift_forecasts(
            times, d_pred, d_base, group_val=district_id, is_district=True
        )
        warnings = (
            ["This district contains non-geographic TLC zones (264 Unknown, 265 Outside NYC)."]
            if district_id == "special_unassigned"
            else []
        )
        return {
            **self.district_meta[district_id],
            "n_zones": len(self.district_zones[district_id]),
            "zone_ids": self.district_zones[district_id],
            "forecast_origin": origin.isoformat(),
            "horizon_shifts": len(shifts),
            "timezone": self.meta["timezone"],
            "model_name": self.meta["model_name"],
            "model_version": self.meta["model_version"],
            "mlflow_run_id": self.meta["mlflow_run_id"],
            "data_version": self.meta["data_version"],
            "baseline_name": "seasonal_naive_168h",
            "prediction_interval": interval_meta,
            "shifts": shifts,
            "warnings": warnings,
        }

    def predict_zone(
        self, zone_id: int, origin: pd.Timestamp, horizon_hours: int = 168
    ) -> dict[str, Any]:
        preds, baseline, times = self._get_horizon_batch(origin, horizon_hours)[zone_id]
        preds = preds[:horizon_hours]
        baseline = baseline[:horizon_hours]
        times = times[:horizon_hours]
        hourly = [
            {
                "pickup_hour": ts.isoformat(),
                "horizon_step": step,
                "predicted_trips": round(float(p), 2),
                "baseline_trips": round(float(b), 2),
            }
            for step, (ts, p, b) in enumerate(zip(times, preds, baseline, strict=True), start=1)
        ]
        result: dict[str, Any] = {
            **self.zones_by_id[zone_id],
            "hourly": hourly,
            "warnings": self.zone_warnings(zone_id),
        }
        if self.shift_bundle is not None:
            shifts, interval_meta = self._build_shift_forecasts(
                times, preds, baseline, group_val=self.zones_by_id[zone_id]["zone_tier"], is_district=False
            )
            result["shifts"] = shifts
            result["prediction_interval"] = interval_meta
        return result

    def predict_district(
        self,
        district_id: str,
        origin: pd.Timestamp,
        horizon_hours: int = 168,
        include_zones: bool = True,
    ) -> dict[str, Any]:
        zids = self.district_zones[district_id]
        batch = self._get_horizon_batch(origin, horizon_hours)
        d_pred_full, d_base_full, times_full = self._district_cache[
            (origin.isoformat(), 168, district_id)
        ]
        dist_pred = d_pred_full[:horizon_hours]
        dist_base = d_base_full[:horizon_hours]
        times = times_full[:horizon_hours]
        zone_payloads: list[dict[str, Any]] = []
        warnings: list[str] = []

        if include_zones:
            for zid in zids:
                preds, base, _ = batch[zid]
                preds = preds[:horizon_hours]
                base = base[:horizon_hours]
                zone_payloads.append(
                    {
                        "zone_id": zid,
                        "zone_name": self.zones_by_id[zid]["zone_name"],
                        "borough": self.zones_by_id[zid]["borough"],
                        "zone_tier": self.zones_by_id[zid]["zone_tier"],
                        "total_predicted_trips": round(float(np.sum(preds)), 2),
                        "total_baseline_trips": round(float(np.sum(base)), 2),
                        "hourly": [
                            {
                                "pickup_hour": ts.isoformat(),
                                "horizon_step": step,
                                "predicted_trips": round(float(p), 2),
                                "baseline_trips": round(float(b), 2),
                            }
                            for step, (ts, p, b) in enumerate(
                                zip(times, preds, base, strict=True), start=1
                            )
                        ],
                        "warnings": self.zone_warnings(zid),
                    }
                )
        if district_id == "special_unassigned":
            warnings.append("This district contains non-geographic TLC zones (264 Unknown, 265 Outside NYC).")

        district_hourly = [
            {
                "pickup_hour": ts.isoformat(),
                "horizon_step": step,
                "predicted_trips": round(float(p), 2),
                "baseline_trips": round(float(b), 2),
                "n_zones": len(zids),
            }
            for step, (ts, p, b) in enumerate(
                zip(times, dist_pred, dist_base, strict=True), start=1
            )
        ]
        result: dict[str, Any] = {
            **self.district_meta[district_id],
            "n_zones": len(zids),
            "zone_ids": zids,
            "forecast_origin": origin.isoformat(),
            "horizon_hours": horizon_hours,
            "timezone": self.meta["timezone"],
            "model_name": self.meta["model_name"],
            "model_version": self.meta["model_version"],
            "mlflow_run_id": self.meta["mlflow_run_id"],
            "data_version": self.meta["data_version"],
            "baseline_name": "seasonal_naive_168h",
            "total_predicted_trips": round(float(np.sum(dist_pred)), 2),
            "total_baseline_trips": round(float(np.sum(dist_base)), 2),
            "district_hourly": district_hourly,
            "warnings": warnings,
        }
        if include_zones:
            result["zones"] = zone_payloads
        if self.shift_bundle is not None:
            shifts, interval_meta = self._build_shift_forecasts(
                times, dist_pred, dist_base, group_val=district_id, is_district=True
            )
            result["shifts"] = shifts
            result["prediction_interval"] = interval_meta
        return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Build compact serving cache for FastAPI")
    ap.add_argument("--features", default=str(FEATURES_PATH))
    ap.add_argument("--model", default=str(CHAMPION_MODEL_PATH))
    ap.add_argument("--out-dir", default=str(SERVING_DIR))
    args = ap.parse_args()
    out = build_serving_bundle(args.features, args.model, args.out_dir)
    print(f"Wrote serving bundle to {out}")


if __name__ == "__main__":
    main()

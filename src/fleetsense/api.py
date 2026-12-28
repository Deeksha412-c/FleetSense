"""FastAPI prediction service returning both taxi-zone and courier-district forecasts.

Uses the champion LightGBM L1 model (``lgbm_l1``, MLflow run
``cf4273279cd14b5090ad681e7ca55516``) and a compact precomputed history bundle
(``data/serving/``) loaded once at startup for sub-300 ms p95 latency (NFR-05).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query

from fleetsense.districts import DISTRICT_MAP_PATH
from fleetsense.serving import SERVING_DIR, ForecastEngine


def create_app(
    serving_dir: str | None = None,
    district_map_path: str | None = None,
    preload: bool = True,
) -> FastAPI:
    """Create the FastAPI application (supports isolated paths for testing)."""
    state: dict[str, ForecastEngine | None] = {"engine": None}

    def _load_engine() -> ForecastEngine | None:
        sdir = serving_dir if serving_dir is not None else SERVING_DIR
        dmap = district_map_path if district_map_path is not None else DISTRICT_MAP_PATH
        try:
            return ForecastEngine(serving_dir=sdir, district_map_path=dmap)
        except FileNotFoundError:
            return None

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if preload:
            state["engine"] = _load_engine()
        yield

    app = FastAPI(
        title="FleetSense Prediction API",
        version="2.0.0",
        description=(
            "7-day hourly pickup demand forecasts for NYC taxi zones and rolled-up "
            "courier districts, powered by LightGBM (L1) beside the seasonal-naive baseline."
        ),
        lifespan=lifespan,
    )

    def _require_engine() -> ForecastEngine:
        eng = state["engine"]
        if eng is None:
            raise HTTPException(
                status_code=503,
                detail="Forecast model bundle is not loaded. Run `make serve-prep` first.",
            )
        return eng

    @app.get("/", tags=["meta"])
    def root() -> dict[str, Any]:
        return {
            "service": "FleetSense Prediction API",
            "version": "2.0.0",
            "docs": "/docs",
            "openapi": "/openapi.json",
            "endpoints": {
                "health": "/health",
                "version": "/version",
                "zones": "/zones",
                "districts": "/districts",
                "zone_forecast": "/forecasts/161",
                "zone_shifts": "/forecasts/161/shifts",
                "district_forecast": "/forecasts/districts/manhattan_midtown",
                "district_shifts": "/forecasts/districts/manhattan_midtown/shifts",
            },
        }

    @app.get("/health", tags=["meta"])
    def health() -> dict[str, Any]:
        eng = state["engine"]
        if eng is None:
            raise HTTPException(
                status_code=503,
                detail="Model bundle unavailable.",
            )
        return {
            "status": "ok",
            "model_loaded": True,
            "n_zones": len(eng.zones_by_id),
            "n_districts": len(eng.district_zones),
        }

    @app.get("/version", tags=["meta"])
    def version() -> dict[str, Any]:
        eng = _require_engine()
        m = eng.meta
        out: dict[str, Any] = {
            "api_version": m["api_version"],
            "model_name": m["model_name"],
            "model_version": m["model_version"],
            "mlflow_run_id": m["mlflow_run_id"],
            "data_version": m["data_version"],
            "trained_through": m["trained_through"],
            "default_origin": m["default_origin"],
            "timezone": m["timezone"],
            "n_zones": len(eng.zones_by_id),
            "n_districts": len(eng.district_zones),
            "shifts_enabled": eng.shift_bundle is not None,
        }
        if eng.shift_bundle is not None:
            out["interval_level"] = eng.shift_bundle["interval_level"]
            out["backtest_zone_coverage_pct"] = eng.shift_bundle["backtest_zone_coverage_pct"]
            out["backtest_district_coverage_pct"] = eng.shift_bundle["backtest_district_coverage_pct"]
        return out

    @app.get("/zones", tags=["reference"])
    def list_zones() -> dict[str, Any]:
        eng = _require_engine()
        return {
            "count": len(eng.zones_by_id),
            "zones": [eng.zones_by_id[z] for z in sorted(eng.zones_by_id)],
        }

    @app.get("/districts", tags=["reference"])
    def list_districts() -> dict[str, Any]:
        eng = _require_engine()
        items = [
            {
                **eng.district_meta[did],
                "n_zones": len(eng.district_zones[did]),
                "zone_ids": eng.district_zones[did],
            }
            for did in sorted(eng.district_zones)
        ]
        return {"count": len(items), "districts": items}

    # IMPORTANT: register specific /shifts and /districts routes before /forecasts/{zone_id}
    @app.get("/forecasts/districts/{district_id}/shifts", tags=["shifts"])
    def forecast_district_shifts(
        district_id: str,
        horizon_shifts: int = Query(default=42, ge=1, le=42),
        origin_time: str | None = Query(default=None),
    ) -> dict[str, Any]:
        eng = _require_engine()
        if eng.shift_bundle is None:
            raise HTTPException(
                status_code=503,
                detail="Shift interval calibration bundle is missing. Run `make shifts` first.",
            )
        if district_id not in eng.district_zones:
            valid = ", ".join(sorted(eng.district_zones))
            raise HTTPException(
                status_code=404,
                detail=f"Unknown district_id '{district_id}'. Valid IDs: {valid}.",
            )
        try:
            origin = eng.resolve_origin(origin_time)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return eng.predict_district_shifts(
            district_id=district_id,
            origin=origin,
            horizon_shifts=horizon_shifts,
        )

    @app.get("/forecasts/districts/{district_id}", tags=["forecasts"])
    def forecast_district(
        district_id: str,
        horizon_hours: int = Query(default=168, ge=1, le=168),
        origin_time: str | None = Query(default=None),
        include_zones: bool = Query(default=True),
        include_shifts: bool = Query(default=True),
    ) -> dict[str, Any]:
        eng = _require_engine()
        if district_id not in eng.district_zones:
            valid = ", ".join(sorted(eng.district_zones))
            raise HTTPException(
                status_code=404,
                detail=f"Unknown district_id '{district_id}'. Valid IDs: {valid}.",
            )
        try:
            origin = eng.resolve_origin(origin_time)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        res = eng.predict_district(
            district_id=district_id,
            origin=origin,
            horizon_hours=horizon_hours,
            include_zones=include_zones,
        )
        if not include_shifts:
            res.pop("shifts", None)
            res.pop("prediction_interval", None)
        return res

    @app.get("/forecasts/{zone_id}/shifts", tags=["shifts"])
    def forecast_zone_shifts(
        zone_id: int,
        horizon_shifts: int = Query(default=42, ge=1, le=42),
        origin_time: str | None = Query(default=None),
    ) -> dict[str, Any]:
        eng = _require_engine()
        if eng.shift_bundle is None:
            raise HTTPException(
                status_code=503,
                detail="Shift interval calibration bundle is missing. Run `make shifts` first.",
            )
        if zone_id not in eng.zones_by_id:
            raise HTTPException(
                status_code=404,
                detail=f"zone_id {zone_id} not found in dim_zones (valid range: 1-265).",
            )
        try:
            origin = eng.resolve_origin(origin_time)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return eng.predict_zone_shifts(
            zone_id=zone_id,
            origin=origin,
            horizon_shifts=horizon_shifts,
        )

    @app.get("/forecasts/{zone_id}", tags=["forecasts"])
    def forecast_zone(
        zone_id: int,
        horizon_hours: int = Query(default=168, ge=1, le=168),
        origin_time: str | None = Query(default=None),
        include_district_view: bool = Query(default=True),
        include_shifts: bool = Query(default=True),
    ) -> dict[str, Any]:
        eng = _require_engine()
        if zone_id not in eng.zones_by_id:
            raise HTTPException(
                status_code=404,
                detail=f"zone_id {zone_id} not found in dim_zones (valid range: 1-265).",
            )
        try:
            origin = eng.resolve_origin(origin_time)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        zres = eng.predict_zone(zone_id=zone_id, origin=origin, horizon_hours=horizon_hours)
        payload: dict[str, Any] = {
            "zone_id": zres["zone_id"],
            "zone_name": zres["zone_name"],
            "borough": zres["borough"],
            "service_zone": zres["service_zone"],
            "zone_tier": zres["zone_tier"],
            "district_id": zres["district_id"],
            "district_name": zres["district_name"],
            "district_group": zres["district_group"],
            "forecast_origin": origin.isoformat(),
            "horizon_hours": horizon_hours,
            "timezone": eng.meta["timezone"],
            "model_name": eng.meta["model_name"],
            "model_version": eng.meta["model_version"],
            "mlflow_run_id": eng.meta["mlflow_run_id"],
            "data_version": eng.meta["data_version"],
            "baseline_name": "seasonal_naive_168h",
            "hourly": zres["hourly"],
            "warnings": zres["warnings"],
        }
        if include_shifts and "shifts" in zres:
            payload["shifts"] = zres["shifts"]
            payload["prediction_interval"] = zres["prediction_interval"]
        if include_district_view:
            dres = eng.predict_district(
                district_id=zres["district_id"],
                origin=origin,
                horizon_hours=horizon_hours,
                include_zones=False,
            )
            payload["district_view"] = {
                "district_id": dres["district_id"],
                "district_name": dres["district_name"],
                "district_group": dres["district_group"],
                "n_zones": dres["n_zones"],
                "total_predicted_trips": dres["total_predicted_trips"],
                "total_baseline_trips": dres["total_baseline_trips"],
                "hourly": dres["district_hourly"],
            }
        return payload

    return app


app = create_app()

# Changelog

All notable changes to **FleetSense** are documented in this file. Format follows semantic versioning and Conventional Commits (PRD Section 6).

## [v2.0.0] — 2026-12-28

### Added
- **Pre-feature validation gate (`src/fleetsense/validation.py`):** Pandera raw structural check, 6 DuckDB row-level quarantine rules written idempotently to `trips_quarantine`, clean-row Pandera verification, hard-stop `DataQualityError`, `validation_run_log` audit table, and `reports/tables/validation_quarantine_summary.csv`.
- **Zero-leakage feature pipeline (`src/fleetsense/features.py`):** 35-column zone-hour feature table over DuckDB/Parquet with `>= 168h` lag/rolling floor, US federal public-holiday flags, DST flags, dedicated per-function pytest files, automated truncation-invariance leakage tests with negative controls, and ADR `docs/decisions/0002-feature-time-windows.md`.
- **Seasonal-naive baseline & model comparison (`src/fleetsense/baseline.py`, `src/fleetsense/splits.py`, `src/fleetsense/train.py`):** 4 expanding-window Mon–Sun rolling-origin folds (`fold_1`–`fold_4`) comparing `seasonal_naive_168h`, `lgbm_poisson`, `lgbm_l1`, and `statsmodels_stl_arima`, all tracked in MLflow (`fleetsense-phase2`). Champion `lgbm_l1` (`cf4273279cd14b5090ad681e7ca55516`) recorded in `docs/decisions/0003-model-selection.md`.
- **Client courier districts (FR-2.08 / AC-2.5, `src/fleetsense/districts.py`):** Mapped all 265 TLC zones to 11 courier districts (`src/fleetsense/reference/zone_districts.csv`), DuckDB `zone_district_map` & `dim_districts` tables, district forecast rollup evaluation, and dual-view API endpoints.
- **Change Request CR-2 (`src/fleetsense/shifts.py`):** Impact estimate (`docs/cr-2-impact-estimate.md`), 42 four-hour shift blocks (`S1`–`S6`), nominal 80% split-conformal signed residual intervals (`docs/decisions/0004-prediction-interval-calibration.md`), coverage reporting (`76.44%` zone / `61.47%` district OOS), MLflow run `efa82927c73f461cb623196911ddfe60`, and `/shifts` API endpoints.
- **FastAPI prediction service & deployment (`src/fleetsense/serving.py`, `src/fleetsense/api.py`, `Dockerfile`, `render.yaml`):** Deployed live to `https://fleetsense-api-d2pu.onrender.com` (`13.2 ms` local `uvicorn` p95) with Swagger UI (`/docs`), `/version`, zone/district/shift endpoints, and POSIX-safe model paths.
- **Phase 2 documentation & deliverables:** `docs/technical-design.md`, `docs/model-card.md`, `docs/data-quality-report.md`, `docs/test-report.md`, `docs/user-guide.md`, `docs/runbook.md`, `docs/release-notes.md`, `docs/release-checklist.md`, and `reports/evaluation.md`.
- **CI tag trigger:** Updated `.github/workflows/ci.yml` to run on `v*` tags in addition to `main` and pull requests.

## [v1.0.0] — Phase 1

- Initial TLC yellow-taxi ingestion (12 months, `2025-01`–`2025-12`), validation with quarantine, DuckDB warehouse (`dim_zones`, `dim_calendar`, `fact_trips`, `hourly_demand`), EDA reports/figures, Streamlit operations dashboard (with CR-1 revenue breakdown), and baseline GitHub Actions CI.

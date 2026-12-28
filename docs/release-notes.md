# Release notes: v2.0.0 (D-2.7)

**Release target:** `v2.0.0` (builds on Phase 1 `v1.0.0`)
**Prediction API URL:** https://fleetsense-api-d2pu.onrender.com (deployed on Render free tier via `render.yaml`)
**Dashboard URL:** `<Streamlit Community Cloud URL>`
**Champion model MLflow run ID:** `cf4273279cd14b5090ad681e7ca55516` (`lgbm_l1`)

## Delivered
- **Pre-feature validation gate (`src/fleetsense/validation.py`):** Pandera structural check, 6 DuckDB row-level quarantine rules written to `trips_quarantine` with `reason`, clean-row Pandera check, hard-stop `DataQualityError`, and `validation_run_log` counts (`48,722,602` in = `45,327,684` valid + `3,394,918` quarantined, `6.97%`).
- **Zero-leakage feature pipeline (`src/fleetsense/features.py`):** 35-column zone-hour feature table over DuckDB/Parquet with `>= 168h` lag/rolling floor, US federal public-holiday flags, DST date flags, dedicated per-function pytest files, automated truncation-invariance leakage tests (with negative controls), and ADR `docs/decisions/0002-feature-time-windows.md`.
- **Baseline & model comparison (`src/fleetsense/baseline.py`, `src/fleetsense/train.py`):** Scored `seasonal_naive_168h`, `lgbm_poisson`, `lgbm_l1`, and `statsmodels_stl_arima` across 4 expanding-window Mon–Sun folds (`fold_1`–`fold_4`), all tracked in MLflow (`fleetsense-phase2`). Selected `lgbm_l1` (`MAE = 5.3635`, `+16.64%` vs SN `6.4338`) in `docs/decisions/0003-model-selection.md`.
- **Client requirement FR-2.08 / AC-2.5 (`src/fleetsense/districts.py`):** Mapped all `265` taxi zones to `11` courier districts (`src/fleetsense/reference/zone_districts.csv`), materialized `zone_district_map` and `dim_districts` in DuckDB, rolled forecasts up with exact sum reconciliation, and exposed both views in the API.
- **Change request CR-2 / AC-2.4 (`src/fleetsense/shifts.py`):** Impact estimate (`docs/cr-2-impact-estimate.md`, dated `28 Dec 2026`), 42 four-hour shift blocks (`S1`–`S6`), nominal `80%` split-conformal signed residual intervals (`docs/decisions/0004-prediction-interval-calibration.md`), MLflow run `efa82927c73f461cb623196911ddfe60`, and `/shifts` API endpoints.
- **FastAPI prediction service (`src/fleetsense/api.py`, `src/fleetsense/serving.py`, `Dockerfile`, `render.yaml`):** Live OpenAPI docs (`/docs`, `/openapi.json`), `/health`, `/version`, `/zones`, `/districts`, `/forecasts/{zone_id}`, `/forecasts/{zone_id}/shifts`, `/forecasts/districts/{district_id}`, and `/forecasts/districts/{district_id}/shifts`.

## Change request CR-2 outcome
- **Impact estimate:** `docs/cr-2-impact-estimate.md` (`13–16 h`, issued `21 Dec 2026`, estimated & delivered `28 Dec 2026`).
- **Backtest coverage (`fold_2`–`fold_4`, strictly prior-fold calibrated, nominal `80.0%`):**
  - Zone overall (`33,390` shifts): **`76.44%`** coverage | mean width `44.79` | shift MAE `16.98` vs SN `21.64` (`+21.55%`)
  - District overall (`1,386` shifts): **`61.47%`** coverage | mean width `898.41` | shift MAE `349.16` vs SN `427.01` (`+18.23%`)

## Performance (NFR-05)
- **Validation + 12-month feature pipeline:** `29.59 s` on a laptop (limit: `< 900 s`).
- **4-fold model training & comparison (LightGBM × 2 + statsmodels across 265 zones):** `564.8 s` (`9.4 min`, limit: `< 900 s`).
- **Prediction API timing run (`uvicorn` over local TCP HTTP, `30` requests/group, keep-alive, `28 Dec 2026`; limit: `< 300 ms` p95):**

| Endpoint group (zones: `161`, `132`, `237` / districts: `manhattan_midtown`, `airports`, `queens`) | Mean | p50 | **p95** | Max |
|---|---:|---:|---:|---:|
| `GET /forecasts/{zone_id}` (`168h` + `district_view` + `42` shifts) | `10.7 ms` | `10.5 ms` | **`13.2 ms`** | `13.9 ms` |
| `GET /forecasts/{zone_id}/shifts` (`42` shifts, 80% interval) | `5.0 ms` | `5.0 ms` | **`6.5 ms`** | `8.0 ms` |
| `GET /forecasts/districts/{district_id}` (incl. all constituent zones + `42` shifts) | `34.7 ms` | `24.8 ms` | **`77.2 ms`** | `83.2 ms` |
| `GET /forecasts/districts/{district_id}/shifts` (`42` shifts, 80% interval) | `6.8 ms` | `6.6 ms` | **`8.5 ms`** | `11.9 ms` |

- **Deployed Render verification (`https://fleetsense-api-d2pu.onrender.com`, `28 Dec 2026`, `30` requests/group, keep-alive, post-warmup, measured from India):**
  - `/health` → `200 OK`, `/version` → `200 OK` (`v2.0.0`, `shifts_enabled: true`), `/docs` → `200 OK` (Swagger UI), `/openapi.json` → `200 OK` (all 9 routes)
  - Zones `161` (Midtown Center), `132` (JFK Airport), `237` (Upper East Side South) → each returned `168` hourly + `42` shifts + `district_view`

| Live Render endpoint group (end-to-end incl. trans-continental RTT) | Mean | p50 | **p95** | Max |
|---|---:|---:|---:|---:|
| `GET /forecasts/{zone_id}` (`168h` + `district_view` + `42` shifts) | `836.2 ms` | `421.1 ms` | `2775.5 ms` | `3475.9 ms` |
| `GET /forecasts/{zone_id}/shifts` (`42` shifts, 80% interval) | `439.2 ms` | `412.9 ms` | `570.4 ms` | `716.4 ms` |
| `GET /forecasts/districts/{district_id}/shifts` (`42` shifts, 80% interval) | `403.3 ms` | `409.3 ms` | `456.8 ms` | `463.5 ms` |

*(Honest note: server-side `uvicorn` p95 is **`13.2 ms`**, well under the `300 ms` NFR-05 limit. End-to-end requests from India to Render's free tier carry a ~`400 ms` baseline trans-continental network RTT floor plus occasional free-tier CPU bursts on the larger combined hourly + district + shifts JSON payload. Pass `?include_district_view=false&include_shifts=false` for minimal payload size, or test from the same cloud region as Render.)*

## Known issues & honest limitations
- **District aggregation bias:** `lgbm_l1` wins zone-level MAE (`5.3635` vs `statsmodels_stl_arima`'s `5.3677`), but L1's median-seeking downward bias compounds when summed across zones (`bias = -81.43` per district-hour vs `statsmodels`'s `MAE = 83.99`, `bias = -36.57`).
- **Interval under-coverage in high-volume segments:** `high` (`62.89%`), `medium` (`63.78%`), and district totals (`61.47%`) fall below nominal `80%` due to cross-week residual shift and only `1–3` prior calibration weeks.
- **Holiday-shock fold:** `lgbm_l1` trailed `seasonal_naive_168h` on `fold_1` (Labor Day, `-1.91%`); only 12 months of history were available.
- **DST wall-clock timestamps:** `2025-03-09 02:00` is zero-filled on the spine; `2025-11-02 01:00` combines two wall-clock hours (`fold_3`).
- **TLC publication lag:** Offline backtests simulate observations available through `t_0`; real TLC monthly drops lag by several weeks.

---

\# Release notes: v1.0.0 (D-1.7)



\## Delivered

Ingestion of 12 months, validation with quarantine, warehouse models, metrics, exploratory analysis,

Streamlit dashboard (<URL>), findings report, change request CR-1.



\## Change request CR-1

<paste the impact estimate from my previous message, with effort filled in>



\## Performance (NFR-05)

12 months load and validate in 16 s on a laptop (downloads excluded).

Dashboard query time: <measure it; must be under 2 s>.



\## Data quality

See `docs/data-quality-report.md`.



\## Known issues

\- Utilisation is a proxy (no fleet-size data in the TLC files).

\- "Surcharges" in CR-1 include all non-fare fees except tips; Finance should confirm the definition.

\- Dashboard uses aggregate data only; trip-level drill-down is not available.


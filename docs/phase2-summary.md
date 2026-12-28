# FleetSense Phase 2 — One-Page Summary

**Document ref:** `LV-DS-FLEETSENSE-P2` v1.0 (Sections 1, 2, 3, and 6) · **Release:** `v2.0.0` · **Timeline:** 7 Dec 2026 – 7 Jan 2027

## Goal

MetroCab currently schedules taxis and drivers by gut feel and last week's spreadsheet, leaving vehicles idle in some neighborhoods while riders wait in others. Phase 2 turns Phase 1's validated trip warehouse into a **seven-day-ahead hourly demand forecasting service**: given everything observed up to forecast time $t_0$, predict how many validated pickups will happen in each of New York City's **265 taxi zones** for every one of the next **168 hours** (`t_0 + 1h` through `t_0 + 168h`).

To be genuinely useful rather than merely accurate on paper, forecasts must:
- **Never peek into the future** — every feature and split respects what is known at prediction time (`>= 168h` lag/rolling floor).
- **Earn their keep honestly** — compared against a same-hour-last-week seasonal-naive baseline across rolling-origin backtest folds, naming every segment where a model falls short.
- **Serve operations directly** — exposed through a documented FastAPI service (`< 300 ms` p95 server latency), extended by **CR-2** into **four-hour operational shifts** (`S1`–`S6`, 42 shifts/week) with nominal 80% prediction intervals and reported empirical coverage.

## Data Window

- **Source & window:** Public **NYC TLC Yellow Taxi Trip Records** covering **`2025-01-01 00:00` through `2025-12-31 23:00`** (`12` monthly Parquet files, downloaded by script and never committed to Git) plus `taxi_zone_lookup.csv` (`265` zones).
- **Validated volume:** `48,722,602` raw rows in → **`45,327,684` valid trips** passed downstream and **`3,394,918` (`6.97%`) quarantined** with explicit reason codes (`NEGATIVE_FARE`, `DROPOFF_NOT_AFTER_PICKUP`, `PICKUP_OUTSIDE_MONTH`).
- **Complete grid & warm-up:** `265 × 8,760 = 2,321,400` zone-hour cells (`39.7%` zero-demand hours explicitly filled with `0`). The first **35 days (`2025-01-01`–`2025-02-04`)** serve strictly as lag/rolling warm-up history; complete training rows begin **`2025-02-05 00:00`**.
- **Backtest & holdout windows (Mon–Sun, 168 h each):**
  - `fold_1`: `2025-09-01`–`2025-09-07` *(Labor Day week)* · `fold_2`: `2025-10-06`–`2025-10-12` *(regular autumn week)*
  - `fold_3`: `2025-11-03`–`2025-11-09` *(post-DST fall-back)* · `fold_4`: `2025-12-01`–`2025-12-07` *(post-Thanksgiving)*
  - Locked final holdout: `2025-12-15`–`2025-12-21` *(untouched during model selection)*
- **Wall-clock note:** TLC timestamps are naive local `America/New_York` time (`2025-03-09 02:00` skipped; `2025-11-02 01:00` doubled). Offline backtests assume trips through $t_0$ are available at forecast time; real monthly TLC drops arrive weeks later.

## Business Question

> **Team Workspace ("Your client"):** *"We plan couriers by district, not by taxi zone. Please add a district mapping table, roll the zone forecasts up to districts, and make the API return both views, because my shift leads only think in districts."*

- **Target:** `district_trips` — the sum of validated pickup `trips` across all taxi zones assigned to each of **11 courier districts** (`5` Manhattan districts, `4` outer boroughs, `Airports`, and `Unknown / Outside NYC`; `265` zones total, 0 unmapped, 0 duplicates).
- **Evaluation:** District-level MAE, RMSE, WAPE, bias, and skill vs. `seasonal_naive_168h` across all 4 folds, plus exact zone-to-district sum reconciliation.
- **API & key finding:** `/forecasts/{zone_id}` returns both the zone forecast and its parent `district_view`; `/forecasts/districts/{district_id}` returns the rolled-up `district_hourly` forecast alongside every constituent zone. At the **zone level**, `lgbm_l1` leads MAE (`5.3635`, `+16.64%` vs SN `6.4338`); when **summed to districts**, L1's median bias compounds (`bias = -81.43`, `MAE = 102.55`), whereas `statsmodels_stl_arima` achieves `MAE = 83.99` (`+26.63%` vs SN `114.47`) — flagged for a `v2.1` district model upgrade.

## Acceptance Snapshot (PRD Section 6)

| Criterion | Summary requirement | Key evidence |
|---|---|---|
| **AC-2.1** | Beats seasonal-naive overall; losing segments named | `lgbm_l1` MAE `5.3635` vs SN `6.4338` (`+16.64%`); loses only on `fold_1` (`-1.91%`) — see `reports/evaluation.md` |
| **AC-2.2** | No leakage | `>= 168h` floor; truncation-invariance tests + 3 negative controls (`tests/test_features_leakage.py`) |
| **AC-2.3** | API usable within `< 300 ms` p95 | Live at `https://fleetsense-api-d2pu.onrender.com/docs`; local `uvicorn` p95 = `13.2 ms` |
| **AC-2.4** | CR-2 shifts + intervals + coverage | 42 four-hour shifts served; `76.44%` zone / `61.47%` district OOS coverage (nominal `80%`) |
| **AC-2.5** | Client requirement extended & documented | `zone_districts.csv`, `districts.py`, dual-view API, `tests/test_districts.py`, `docs/model-card.md` |

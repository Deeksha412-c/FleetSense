# FleetSense Phase 2: Technical Design Document

| Field | Value |
|---|---|
| **Document ID** | LV-DS-FLEETSENSE-P2-TDD |
| **Release target** | `v2.0.0` (builds on Phase 1 `v1.0.0`) |
| **PRD reference** | `LV-DS-FLEETSENSE-P2` v1.0 |
| **Milestone** | M2.1 — Technical design document updated and approved |
| **Target approval date** | 9 Dec 2026 |
| **Status** | Draft — **Pending mentor approval** (see [Sign-off](#10-mentor-approval)) |
| **Data foundation** | NYC TLC yellow-taxi trips, `2025-01-01` to `2025-12-31` (`45,327,684` validated trips across `265` taxi zones) |

> **Approval status note:** As of 28 Dec 2026, written mentor approval for M2.1 (due 9 Dec 2026) has not yet been recorded in this repository. Do not treat this document as approved until a mentor signs off in Section 10 or via pull request approval.

---

## 1. Purpose and Scope

This document defines the forecasting design for **FleetSense Phase 2: Forecasting Models and Prediction Service** for MetroCab, covering:

- **Targets** and evaluation metrics (hourly zone demand, 7-day horizon, and CR-2 4-hour shifts)
- **Feature list** strictly restricted to information known at forecast time (zero leakage)
- **Time-based split plan** for honest rolling-origin backtesting
- **Seasonal-naive baseline** and candidate model families
- **Prediction API contract** (FastAPI service with input validation, versioning, and OpenAPI docs)

**Out of scope** (PRD Section 4.3): deep-learning models, real-time streaming, and paid cloud data platforms.

**Technology standard** (PRD Section 7): Python `>=3.11` with `uv.lock`, Parquet + DuckDB, pandas + pandera, scikit-learn / LightGBM / statsmodels, MLflow, FastAPI, Streamlit, Prefect, Docker, GitHub Actions, pytest, ruff, Evidently.

---

## 2. Targets

### 2.1 Primary Target: Hourly Demand per Zone

| Property | Definition |
|---|---|
| **Target variable** | `trips` (`INTEGER`, non-negative integer count of validated pickup trips) |
| **Granularity** | One row per `(zone_id, pickup_hour)` — pickup taxi zone (`dim_zones.zone_id`, 265 zones) × local wall-clock hour (`date_trunc('hour', pickup_at)`) |
| **Source** | `hourly_demand` built from `trips_clean` via [sql/03_fact_trips.sql](../sql/03_fact_trips.sql) and [sql/04_hourly_demand.sql](../sql/04_hourly_demand.sql). Quarantined rows (`trips_quarantine`) are excluded. |
| **Forecast origin ($t_0$)** | The last complete observed hour available at prediction time (e.g., Sunday `23:00` for a Monday–Sunday forecast). |
| **Forecast horizon ($H$)** | **7 days = 168 consecutive hours**: target hours $t = t_0 + h$ for $h \in \{1, 2, \dots, 168\}$. |
| **Prediction constraint** | Point predictions are clipped to $\ge 0$ (`max(0, y_hat)`). Rounding to integers is optional for display only; metrics are computed on unrounded non-negative floats. |

#### Zero-Demand Spine (Critical Warehouse Detail)

`sql/04_hourly_demand.sql` omits zone-hours that had zero pickups (*"Hours with no trips have no row"*). In the 2025 warehouse (`data/warehouse.duckdb`):

- `dim_zones` contains **265** zones (`262` with trips; **3** with zero trips in 2025: `103`, `104` Governor's Island/Ellis Island/Liberty Island, and `110` Great Kills Park).
- `hourly_demand` spans `2025-01-01 00:00` to `2025-12-31 23:00` (`8,760` calendar hours; `8,759` distinct timestamps because `2025-03-09 02:00` is skipped by US Daylight Saving Time).
- Total cells on the full zone × hour grid: `265 × 8,760 = 2,321,400`.
- Non-zero rows in `hourly_demand`: `1,400,006`.
- Absent (zero-demand) cells that **must be explicitly filled with `trips = 0`**: `921,394` (**39.7%** of the grid).

Lags, rolling features, shift totals, and backtest errors must always be computed on the **complete zero-filled `(zone_id, pickup_hour)` spine**, never directly on sparse `hourly_demand`.

#### Special Zones

Zones `264` (`Unknown` / `N/A`, 78,776 trips in 2025) and `265` (`N/A` / `Outside of NYC`, 20,733 trips) are present in `dim_zones` and `hourly_demand`, and zones `103`, `104`, `110` had zero trips in 2025.

- All 265 zones remain in the spine so total citywide demand reconciles with `hourly_demand` (`45,327,684` trips).
- Segments and model cards report metrics both **including all zones** and **excluding special/non-geographic zones (`264`, `265`)**, and API responses flag sparse/zero-history/special zones with a warning message.

### 2.2 Secondary Target: 4-Hour Shift Demand with Prediction Interval (CR-2)

Per PRD Section 4.2 (CR-2), MetroCab operations plans in **four-hour shifts**:

| Shift ID | Label | Local Hours Included |
|---|---|---|
| `S1` | Overnight | `00:00–03:59` (hours 0, 1, 2, 3) |
| `S2` | Early morning | `04:00–07:59` (hours 4, 5, 6, 7) |
| `S3` | Morning | `08:00–11:59` (hours 8, 9, 10, 11) |
| `S4` | Afternoon | `12:00–15:59` (hours 12, 13, 14, 15) |
| `S5` | Evening | `16:00–19:59` (hours 16, 17, 18, 19) |
| `S6` | Late night | `20:00–23:59` (hours 20, 21, 22, 23) |

- **Target**: `shift_trips` = sum of `trips` across the 4 hours in `(zone_id, service_date, shift_id)`.
- **Horizon**: **42 shifts** (7 days × 6 shifts/day) aligned to the same 168-hour horizon.
- **Prediction interval**: nominal **80% interval** `[lower, upper]` (10th to 90th percentile, clipped to $\ge 0$).
- **Calibration approach**: do *not* naively sum hourly `[p10, p90]` bounds (which ignores positive cross-hour error correlation and yields over-wide or miscalibrated shift intervals). Instead, aggregate hourly point forecasts to shift totals and compute **split-conformal / empirical residual quantiles** per `(zone_tier, shift_id)` using held-out past-fold residuals (strictly $\le$ fold origin).
- **Interval evaluation metrics**:
  - **Empirical coverage** (PICP): fraction of actual `shift_trips` with `lower <= actual <= upper` (target: $\approx 80\%$; report gap to nominal).
  - **Mean interval width** (`mean(upper - lower)`) and **pinball loss** at $\alpha \in \{0.10, 0.90\}$.
  - Reported overall, by `zone_tier`, and by `shift_id`.

### 2.3 Client-Specific Requirement (FR-2.08 / AC-2.5)

> **Your client business question:** *"We plan couriers by district, not by taxi zone. Please add a district mapping table, roll the zone forecasts up to districts, and make the API return both views, because my shift leads only think in districts."*

- **Target column:** `district_trips` — the sum of validated `trips` across all constituent `zone_id` values mapped to each `district_id` in [zone_districts.csv](../src/fleetsense/reference/zone_districts.csv) (`zone_district_map` / `dim_districts` in DuckDB: **265** TLC taxi zones mapped cleanly to **11** courier districts — 5 Manhattan districts, 4 outer boroughs, `airports`, and `special_unassigned`), evaluated at `(district_id, pickup_hour)` over the same 7-day (`168`-hour) horizon.
- **Evaluation reported:** District-level **MAE, RMSE, WAPE, bias, and relative MAE skill vs. `seasonal_naive_168h`** across all 4 rolling-origin folds (overall and per `district_id`), plus exact sum reconciliation (`sum(district forecasts) == sum(constituent zone forecasts)`).
- **Reproducible analysis & tests:**
  - Script: `uv run python -m fleetsense.districts` (`make districts`, [districts.py](../src/fleetsense/districts.py)) writes `reports/tables/district_forecast_summary.csv` and `reports/tables/district_forecast_eval.csv`.
  - Automated tests: [test_districts.py](../tests/test_districts.py) (mapping completeness, exact sum conservation, unmapped-zone rejection, DuckDB materialization) and [test_api.py](../tests/test_api.py) (verifies both `/forecasts/{zone_id}` and `/forecasts/districts/{district_id}` return both views and reconcile).
  - API serving: `GET /forecasts/{zone_id}` returns the zone hourly forecast plus `district_view`; `GET /forecasts/districts/{district_id}` returns `district_hourly` plus constituent `zones[]`.
- **Current backtest result (4 folds, `district_trips` per district-hour):** `seasonal_naive_168h` MAE `114.4693` (bias `-66.93`) | `lgbm_l1` MAE `102.5506` (`+10.41%`, bias `-81.43`) | `lgbm_poisson` MAE `101.8413` (`+11.03%`, bias `-66.55`) | **`statsmodels_stl_arima` MAE `83.9856` (`+26.63%`, bias `-36.57`)**. Note: L1's median-seeking negative bias compounds when summed across 19–67 zones per district; flagged for a `v2.1` mean-calibrated / hierarchical district model.

### 2.4 Evaluation Metrics and Reporting Segments

Because `trips` contains many zeros (39.7% of zone-hours), plain MAPE is undefined and must **not** be used.

| Metric | Role | Formula / Notes |
|---|---|---|
| **MAE** | Primary | $\frac{1}{N}\sum \|y - \hat{y}\|$ — interpretable in trips per zone-hour (or per zone-shift). |
| **RMSE** | Secondary | $\sqrt{\frac{1}{N}\sum (y - \hat{y})^2}$ — penalizes large peak-hour misses. |
| **WAPE** | Scale-free summary | $\frac{\sum \|y - \hat{y}\|}{\sum y}$ — safe with zero actuals; defined over segments with $\sum y > 0$. |
| **Bias** | Diagnostics | $\frac{1}{N}\sum (\hat{y} - y)$ — reveals systematic over- or under-forecasting. |
| **Relative skill vs. baseline** | AC-2.1 check | $1 - \frac{\text{MAE}_{\text{model}}}{\text{MAE}_{\text{naive}}}$ (positive = beats seasonal-naive). |

**Required reporting slices** (FR-2.04, AC-2.1):

- **Overall** across all zone-hours (and separately excluding zones `264`, `265`).
- **By zone group (`zone_tier`)**, computed **strictly from training data $\le$ fold origin** (illustrative 2025 full-year counts shown for context only — never used directly in splits):
  - `high` ($\ge$ 500k trips/yr annualized: ~34 zones, ~79.3% of trips)
  - `medium` (50k–499k trips/yr annualized: ~42 zones, ~16.0% of trips)
  - `low` (1k–49k trips/yr annualized: ~152 zones, ~4.6% of trips)
  - `sparse` ($<$ 1k trips/yr annualized: ~37 zones, ~0.02% of trips, including zero-trip zones `103`, `104`, `110`)
- **By hour band**:
  - `night` (`00:00–05:59`), `am_peak` (`06:00–09:59`), `midday` (`10:00–15:59`), `pm_peak` (`16:00–19:59`), `evening` (`20:00–23:59`).
- **By shift band** (`S1`–`S6`) for CR-2.
- **By day type**: weekday vs. weekend vs. public holiday.
- **By horizon day**: Day 1 (`h = 1..24`) through Day 7 (`h = 145..168`) to monitor error behavior across the week.

---

## 3. Features

### 3.1 Strict No-Leakage Rule (NFR-03 / AC-2.2)

For a forecast issued at origin $t_0$ predicting any target hour $t = t_0 + h$ with $h \in \{1, 2, \dots, 168\}$:

- **Target-time deterministic features** (calendar, public holidays, static zone metadata) are known in advance for all $t$.
- **Every historical demand feature (lag or rolling statistic)** for row `(zone_id, t)` uses **only** observations with timestamp $\le t - 168\text{ hours}$.
- Because $h \le 168$, $t - 168 = t_0 + h - 168 \le t_0$. **Every feature is mathematically guaranteed to be known at forecast origin $t_0$** across the entire 7-day horizon — with **zero train/serve skew**, because the exact same `build_features()` function computes features for both training and inference.

```text
Forecast origin: t_0 (last complete observed hour)
History usable for row t = t_0 + h:   ... <= t - 168h <= t_0   |   t_0 + 1 ... t ... t_0 + 168
                                      [==== ALLOWED DATA ====] |   [==== FORECAST HORIZON ====]
                                                                   (no trips from here may enter features)
```

> **Note on horizon-conditioned short lags:** Short lags such as `lag_1h` or `lag_24h` are *not* included in the primary global model because they require data after $t_0$ once $h > 1$ or $h > 24$ (respectively). If a future iteration evaluates an origin-anchored or recursive/direct-per-day variant, it must store `(origin_time, target_time, horizon)` explicitly and undergo a separate leakage review and ADR.

### 3.2 Approved Feature List

Every column below is known at forecast time $t_0$ for all $h \in \{1, \dots, 168\}$:

| Feature name | Group | Definition | Latest data timestamp used | Type |
|---|---|---|---|---|
| `hour` | Calendar | Hour of day of target `pickup_hour` (`0–23`) | Deterministic (target time $t$) | `int8` |
| `dayofweek` | Calendar | Day of week (`0` = Mon … `6` = Sun) | Deterministic ($t$) | `int8` |
| `is_weekend` | Calendar | `1` if `dayofweek in {5, 6}`, else `0` | Deterministic ($t$) | `int8` |
| `day_of_month` | Calendar | Day of month (`1–31`) | Deterministic ($t$) | `int8` |
| `month` | Calendar | Month of year (`1–12`) | Deterministic ($t$) | `int8` |
| `week_of_year` | Calendar | ISO week number (`1–53`) | Deterministic ($t$) | `int8` |
| `hour_sin`, `hour_cos` | Calendar | $\sin/\cos(2\pi \cdot \text{hour} / 24)$ | Deterministic ($t$) | `float32` |
| `dow_sin`, `dow_cos` | Calendar | $\sin/\cos(2\pi \cdot \text{dayofweek} / 7)$ | Deterministic ($t$) | `float32` |
| `is_holiday` | Holiday | `1` if `date(t)` is a US federal / NYC public holiday (see note below) | Deterministic ($t$) | `int8` |
| `is_holiday_eve` | Holiday | `1` if `date(t) + 1 day` is a public holiday | Deterministic ($t$) | `int8` |
| `is_day_after_holiday` | Holiday | `1` if `date(t) - 1 day` is a public holiday | Deterministic ($t$) | `int8` |
| `is_dst_spring_forward` | Calendar | `1` on US DST spring-forward date (`America/New_York`, e.g., `2025-03-09`) | Deterministic ($t$) | `int8` |
| `is_dst_fall_back` | Calendar | `1` on US DST fall-back date (e.g., `2025-11-02`) | Deterministic ($t$) | `int8` |
| `zone_id` | Static zone | Categorical TLC pickup zone ID (`1–265`) | Static lookup (`dim_zones`) | `category` |
| `borough` | Static zone | Categorical borough from `dim_zones` | Static lookup (`dim_zones`) | `category` |
| `service_zone` | Static zone | Categorical service zone from `dim_zones` | Static lookup (`dim_zones`) | `category` |
| `is_airport` | Static zone | `1` if `zone_id in {1, 132, 138}` (EWR, JFK, LGA) | Static lookup (`dim_zones`) | `int8` |
| `zone_tier` | Fold-scoped | Volume tier (`high`/`medium`/`low`/`sparse`) fit **only on train rows $\le t_0$** | Train cutoff $\le t_0$ | `category` |
| `lag_168h` | Lag | `trips` at `(zone_id, t - 168h)` (same hour 1 week ago; also seasonal-naive) | $t - 168\text{h} \le t_0$ | `float32` |
| `lag_336h` | Lag | `trips` at `(zone_id, t - 336h)` (same hour 2 weeks ago) | $t - 336\text{h} \le t_0$ | `float32` |
| `lag_504h` | Lag | `trips` at `(zone_id, t - 504h)` (same hour 3 weeks ago) | $t - 504\text{h} \le t_0$ | `float32` |
| `lag_672h` | Lag | `trips` at `(zone_id, t - 672h)` (same hour 4 weeks ago) | $t - 672\text{h} \le t_0$ | `float32` |
| `same_hod_dow_mean_4w` | Rolling (same-slot) | Mean of `{lag_168h, lag_336h, lag_504h, lag_672h}` | $t - 168\text{h} \le t_0$ | `float32` |
| `same_hod_dow_median_4w` | Rolling (same-slot) | Median of `{lag_168h, lag_336h, lag_504h, lag_672h}` | $t - 168\text{h} \le t_0$ | `float32` |
| `same_hod_dow_std_4w` | Rolling (same-slot) | Sample std of `{lag_168h, lag_336h, lag_504h, lag_672h}` | $t - 168\text{h} \le t_0$ | `float32` |
| `rolling_mean_24h_lag168` | Rolling | Mean of `trips` over `[t - 191h, t - 168h]` (24 hours ending 1 week prior) | $t - 168\text{h} \le t_0$ | `float32` |
| `rolling_mean_168h_lag168` | Rolling | Mean of `trips` over `[t - 335h, t - 168h]` (7 days ending 1 week prior) | $t - 168\text{h} \le t_0$ | `float32` |
| `rolling_std_168h_lag168` | Rolling | Std of `trips` over `[t - 335h, t - 168h]` | $t - 168\text{h} \le t_0$ | `float32` |
| `rolling_max_168h_lag168` | Rolling | Max of `trips` over `[t - 335h, t - 168h]` | $t - 168\text{h} \le t_0$ | `float32` |
| `rolling_mean_672h_lag168` | Rolling | Mean of `trips` over `[t - 839h, t - 168h]` (28 days ending 1 week prior) | $t - 168\text{h} \le t_0$ | `float32` |
| `trend_ratio_1w_vs_4w` | Derived ratio | `(rolling_mean_168h_lag168 + 1) / (rolling_mean_672h_lag168 + 1)` (Laplace-smoothed; clipped to `[0, 10]`) | $t - 168\text{h} \le t_0$ | `float32` |
| `lag_168h_is_holiday` | Holiday lag | `1` if `date(t - 168h)` was a public holiday (alerts model when `lag_168h` reflects a holiday anomaly) | Deterministic ($t - 168\text{h}$) | `int8` |

**Public holiday source (FR-2.01):** `dim_calendar` in Phase 1 ([sql/02_dim_calendar.sql](../sql/02_dim_calendar.sql)) does not yet contain holiday flags. Phase 2 will add a tested holiday helper (using US/New York federal public holidays for 2024–2027, either via a committed static lookup table in `sql/` or the `holidays` package once approved and added to `uv.lock`). Note: `is_holiday_eve` and `is_day_after_holiday` are pure deterministic calendar functions.

**DST handling (`America/New_York`):** TLC timestamps are naive local wall-clock time:
- `2025-03-09 02:00` does not exist (spring-forward gap — filled as `0` only if using a naive hourly grid; excluded from evaluation metrics for that nonexistent hour).
- `2025-11-02 01:00` combines two wall-clock hours into one naive timestamp bucket (fall-back spike visible in warehouse: `8,297` citywide trips at `01:00` vs `7,007` at `00:00` and `2,750` at `02:00`).
- `is_dst_spring_forward` and `is_dst_fall_back` flag those dates explicitly; the exact spine convention (naive local wall-clock hours vs. UTC conversion) will be recorded in `docs/decisions/0002-dst-handling.md`.

### 3.3 Explicitly Excluded (Leakage-Risk) Features

| Excluded column / feature | Reason for exclusion |
|---|---|
| `lag_1h` … `lag_167h` (relative to target $t$) | Uses future data relative to $t_0$ for horizons $h > \text{lag}$ in a 168-hour global model. |
| `revenue_incl_extras`, `revenue_base`, `extras_diff`, `avg_fare` at $t$ | Contemporaneous with target trips; unknown before trips happen. |
| `avg_duration_min`, `occupied_vehicle_hours`, `trip_distance` at $t$ | Contemporaneous with target trips; unknown at prediction time. |
| `do_zone_id`, `tip_amount`, `total_amount`, `payment_type`, `passenger_count` | Trip-level outcomes unknown at forecast time. |
| Observed weather at target hour $t$ | Actual weather at $t$ is future information; historical weather *forecasts* are not in the TLC dataset. |
| Centered rolling windows or backward fills | Uses $t + k$ observations; strict forward/past-only windows only. |
| Full-year `zone_tier`, target encoding, or scalers fit on all 12 months | Leaks validation/test demand magnitude into training. Always fit strictly on $\le$ fold origin. |
| `trips_quarantine` counts | Excluded by data-quality contract (`docs/metrics.md`). |

### 3.4 Feature Table Storage and Leakage Verification

- **Artifact**: `feature_table` stored in DuckDB (`data/warehouse.duckdb`) and/or Parquet (`data/features/hourly_features.parquet`, git-ignored under `/data/`).
- **Primary key**: `(zone_id, pickup_hour)`.
- **Row count (full 2025, after 35-day warm-up)**: `265 × (8,760 - 840) = 2,098,800` rows covering `2025-02-05 00:00` through `2025-12-31 23:00` (`330 × 24 = 7,920` hours × `265` zones, excluding any DST nonexistent hour if dropped).
- **Automated tests (NFR-03, NFR-06, AC-2.2)**:
  - Unit tests for every feature builder function (calendar, holiday, lag, rolling, ratio, zero-fill spine).
  - **Truncation invariance leakage test**: given a cutoff $t_0$, verify that features produced for $[t_0 + 1, t_0 + 168]$ using input trips filtered to `pickup_hour <= t_0` are **exact matches** to features produced from the full dataset (including rows after $t_0$).

---

## 4. Split Plan

### 4.1 Time-Based Design and Warm-Up Window

- **Random splits and standard shuffled k-fold are prohibited** (NFR-03).
- **Dataset span**: `2025-01-01 00:00` (Wed) through `2025-12-31 23:00` (Wed) — 365 days / 8,760 hours.
- **Warm-up history required before the first complete training row**:
  - `lag_672h` needs 28 days (`2025-01-01`–`2025-01-28`); first valid row: `2025-01-29 00:00` (Wed).
  - `rolling_mean_672h_lag168` (`[t - 839h, t - 168h]`) needs 840 hours (`2025-01-01 00:00`–`2025-02-04 23:00`); first full midnight-aligned day with zero missing features is **`2025-02-05 00:00` (Wed)**.
  - Rows prior to `2025-02-05` are retained strictly as lag/rolling history input and dropped from model training (`dropna` only on warm-up rows, never on validation/test rows).

### 4.2 Expanding-Window Rolling-Origin Backtest (4 Folds + Final Holdout)

All folds align to full calendar weeks (**Monday `00:00` – Sunday `23:00`**, `168` hours / `42` shifts) to match the exact 7-day horizon and avoid partial-week day-of-week imbalance. This exceeds the minimum requirement of **3 folds** (FR-2.04).

```mermaid
flowchart LR
    W["Warm-up: Jan 1 - Feb 4<br/>(history only)"] --> F1["Fold 1 Val<br/>Sep 1 - Sep 7"]
    F1 --> F2["Fold 2 Val<br/>Oct 6 - Oct 12"]
    F2 --> F3["Fold 3 Val<br/>Nov 3 - Nov 9"]
    F3 --> F4["Fold 4 Val<br/>Dec 1 - Dec 7"]
    F4 --> T["Final Test (locked)<br/>Dec 15 - Dec 21"]
    T --> H["Holiday Stress Slice<br/>Dec 22 - Dec 28"]
```

| Split | Feature-ready train window | Forecast origin ($t_0$) | Evaluation window (Mon–Sun, 168 h) | Notes |
|---|---|---|---|---|
| **Fold 1** | `2025-02-05` – `2025-08-31` (208 d) | `2025-08-31 23:00` (Sun) | `2025-09-01` – `2025-09-07` | Includes **Labor Day** (`Mon 2025-09-01`) — tests holiday behavior. |
| **Fold 2** | `2025-02-05` – `2025-10-05` (243 d) | `2025-10-05 23:00` (Sun) | `2025-10-06` – `2025-10-12` | Clean regular autumn week (non-holiday baseline check). |
| **Fold 3** | `2025-02-05` – `2025-11-02` (271 d) | `2025-11-02 23:00` (Sun) | `2025-11-03` – `2025-11-09` | Immediately follows **DST fall-back** (`Sun 2025-11-02 01:00`); `lag_168h` for `Nov 9 01:00` hits the doubled hour. |
| **Fold 4** | `2025-02-05` – `2025-11-30` (299 d) | `2025-11-30 23:00` (Sun) | `2025-12-01` – `2025-12-07` | Post-Thanksgiving week (`lag_168h` for `Thu Dec 4` references Thanksgiving Day `Thu Nov 27`). |
| **Final holdout test** | `2025-02-05` – `2025-12-14` (313 d) | `2025-12-14 23:00` (Sun) | `2025-12-15` – `2025-12-21` | **Untouched** until model & hyperparameters are frozen. Not used for tuning. |
| **Holiday stress slice** *(optional report)* | Frozen model trained through `2025-12-14` (lags updated to `t_0`) | `2025-12-21 23:00` (Sun) | `2025-12-22` – `2025-12-28` | Christmas week — reported honestly as a known limitation, never used for tuning. |

### 4.3 Per-Fold Isolation Rules

Inside every fold `f` with origin `t_0`:

1. **Row filter**: training target timestamps satisfy `2025-02-05 00:00 <= t <= t_0`; evaluation target timestamps satisfy `t_0 + 1h <= t <= t_0 + 168h`.
2. **State fit strictly on `t <= t_0`**: `zone_tier` assignment, categorical vocabularies, imputation constants, LightGBM early-stopping splits (if used, carved from the tail of `<= t_0`, e.g., last 14 days before `t_0`), and shift residual interval calibrators (fit on out-of-fold residuals from *earlier* folds, never from the fold being evaluated).
3. **Shift interval calibration**: Folds 1–3 produce out-of-sample shift residuals for Fold 4 diagnostics; Folds 1–4 out-of-sample shift residuals calibrate the **final holdout** prediction intervals (reported honestly with sample size per `(zone_tier, shift_id)`).
4. **No tuning on final test**: model selection and hyperparameter choices are finalized using Folds 1–4 mean metrics before running `2025-12-15`–`2025-12-21` once.
5. **Reproducibility**: fixed random seed (`RANDOM_SEED = 42`), logged to MLflow with git SHA and data version (`2025-01..2025-12` + row counts from `run_log`).

### 4.4 Real-World Data Arrival Assumption (Honest Limitation)

Public NYC TLC monthly Parquet files are published with a delay of several weeks after month-end. In Phase 2 offline evaluation and the demo API, we simulate a near-real-time feed where validated trips through origin $t_0$ are available at prediction time. This assumption will be explicitly stated in the model card (FR-2.07) alongside guidance not to deploy directly onto delayed monthly drops without adjusting the lag floor to the actual publication lag.

---

## 5. Baseline

### 5.1 Seasonal-Naive Hourly Baseline (FR-2.02)

For every zone $z \in \{1, \dots, 265\}$ and target hour $t = t_0 + h$ ($h \in \{1, \dots, 168\}$):

$$\hat{y}^{\text{naive}}_{z, t} = y_{z, t - 168}$$

- **Definition**: trips in the same zone, same day of week, and same hour exactly **one week prior** (`lag_168h` on the zero-filled spine).
- **Cold-start / missing fallback**: `0.0` (e.g., if a zone has no history prior to $t - 168$, or if $t - 168$ falls on a skipped DST hour such as `2025-03-09 02:00`, in which case use `lag_336h` if present, else `0.0`).
- **Execution order**: computed, verified, logged in MLflow (`baseline_seasonal_naive`), and reported **first** on every fold, every segment, and every model comparison table.

### 5.2 Seasonal-Naive Shift Baseline (CR-2)

- **Point forecast**: sum of the 4 hourly seasonal-naive predictions in each `(zone_id, service_date, shift_id)` block (identical to that zone's trip count in the same 4-hour shift one week earlier).
- **Interval baseline**: empirical 10th and 90th percentiles of that zone tier's historical `(actual - seasonal_naive)` shift residuals computed strictly from data $\le t_0$, added to the point forecast and clipped to $\ge 0$.

### 5.3 Candidate Model Families (FR-2.03)

To compare at least **two distinct model families** while respecting laptop memory/runtime constraints (NFR-05: 12 months in under 15 minutes):

| Family | Model | Role & Rationale |
|---|---|---|
| **Baseline** | Seasonal-naive (`lag_168h`) | Mandatory benchmark (FR-2.02); fast, interpretable, strong on regular weekly periodicity. |
| **Family 1: Gradient boosting** | **LightGBM** global panel regressor across all 265 zones | Captures non-linear interactions across lags, rolling stats, calendar/holiday flags, and zone metadata; handles zero-heavy counts well with `objective="poisson"` (compare against `regression_l1` / MAE and `tweedie` on Folds 1–4). Quantile or split-conformal shift intervals for CR-2. |
| **Family 2: Statistical time-series** | **`statsmodels`** seasonal model (e.g., **SARIMAX** / **Holt-Winters ETS** / **STL + ETS** with weekly period `168` or daily+hour seasonal components) | Distinct parametric/statistical family. Note runtime risk: fitting 265 × 4 independent `SARIMAX(period=168)` models is slow; design fits per-zone on `high` tier zones (34 zones = ~79% of trips) and/or compares `STL` decomposition with `ETS`/`ARIMA` residual forecasting, with seasonal-naive or borough-aggregated fallback for `sparse` zones. Tuning time is capped per PRD Section 11. |

All runs (baseline, LightGBM candidates, statistical candidates, final selected model) are logged in **MLflow** (FR-2.05) with: `params`, `data_version`, `git_sha`, `random_seed`, `fold_id`, overall and segmented metrics (`mae`, `rmse`, `wape`, `bias`, CR-2 `coverage`, `interval_width`), feature list artifact, and serialized model artifact.

**Acceptance check (AC-2.1):** Selected model must achieve lower overall MAE than seasonal-naive across the backtest, and the evaluation report and model card must explicitly name every segment (`zone_tier`, `hour_band`, `shift_id`, holiday, sparse zones) where it does *not* beat seasonal-naive.

---

## 6. API Contract

### 6.1 Service Overview (FR-2.06, NFR-05, AC-2.3, AC-2.4)

- **Framework**: FastAPI with Pydantic v2 request/response schemas and Uvicorn server.
- **Documentation**: auto-generated OpenAPI schema at `/openapi.json`, interactive Swagger UI at `/docs`, ReDoc at `/redoc`.
- **Latency budget (NFR-05)**: **p95 < 300 ms** per request.
- **Serving architecture**: at startup (FastAPI lifespan handler), load the serialized model artifact, metadata (`version`, `mlflow_run_id`, `data_version`, `trained_through`), `dim_zones`, and a **compact precomputed lag store** (last 35 days × 265 zones ≈ 222,600 rows, ~5 MB Parquet/DataFrame) into memory. Request handlers never scan `data/warehouse.duckdb` or raw TLC Parquet files.

### 6.2 Endpoints

| Method | Path | Purpose | Success | Errors |
|---|---|---|---|---|
| `GET` | `/health` | Liveness and readiness check (`model_loaded`, `feature_store_loaded`). | `200 OK` | `503` if model unavailable |
| `GET` | `/version` | Service version, model name/version, MLflow `run_id`, training cutoff, data version, git SHA. | `200 OK` | — |
| `GET` | `/zones` | List valid TLC taxi zones (`1–265`) with `borough`, `zone`, `service_zone`, `zone_tier`, `is_special`. | `200 OK` | — |
| `GET` | `/forecasts/{zone_id}` | **Primary endpoint**: 7-day hourly forecast (`1..168` h) and CR-2 4-hour shift forecasts with prediction intervals for one zone. | `200 OK` | `404`, `422`, `503` |
| `GET` | `/forecasts/{zone_id}/shifts` | **CR-2 convenience endpoint**: 4-hour shift forecasts with prediction intervals only. | `200 OK` | `404`, `422`, `503` |

### 6.3 Parameters and Input Validation

| Parameter | Location | Type | Default | Validation rule | Failure response |
|---|---|---|---|---|---|
| `zone_id` | path | `int` | required | Must be an integer present in `dim_zones` (`1..265`). | `422` non-int; `404` unknown zone ID |
| `horizon_hours` | query | `int` | `168` | `1 <= horizon_hours <= 168` (7-day max). On `/shifts`, rounded/validated to full 4-hour blocks (`horizon_shifts`: `1..42`, default `42`). | `422` out of range or non-int |
| `origin_time` | query | `string` (ISO-8601) | latest available origin | Optional; if supplied, must parse as hour-aligned timestamp within available feature-store window (no future origins beyond latest loaded data). | `422` malformed / non-hourly / out-of-range |
| `include_shifts` | query | `bool` | `true` | Only on `/forecasts/{zone_id}`; controls whether `shifts[]` is returned. | `422` invalid boolean |

### 6.4 Response Schemas

#### `GET /version` — `200 OK`

```json
{
  "api_version": "2.0.0",
  "model_name": "fleetsense-lgbm-poisson",
  "model_version": "v2.0.0",
  "mlflow_run_id": "<run-id>",
  "data_version": "tlc-yellow-2025-01..2025-12",
  "trained_through": "2025-12-14T23:00:00",
  "default_origin": "2025-12-31T23:00:00",
  "timezone": "America/New_York",
  "interval_level": 0.80,
  "git_sha": "<commit-sha>"
}
```

#### `GET /forecasts/{zone_id}?horizon_hours=168&include_shifts=true` — `200 OK`

```json
{
  "zone_id": 161,
  "zone_name": "Midtown Center",
  "borough": "Manhattan",
  "service_zone": "Yellow Zone",
  "zone_tier": "high",
  "forecast_origin": "2025-12-31T23:00:00",
  "timezone": "America/New_York",
  "horizon_hours": 168,
  "model_version": "v2.0.0",
  "mlflow_run_id": "<run-id>",
  "data_version": "tlc-yellow-2025-01..2025-12",
  "baseline_name": "seasonal_naive_168h",
  "hourly": [
    {
      "pickup_hour": "2026-01-01T00:00:00",
      "horizon_step": 1,
      "predicted_trips": 142.6,
      "baseline_trips": 138.0
    }
  ],
  "shifts": [
    {
      "service_date": "2026-01-01",
      "shift_id": "S1",
      "shift_label": "00:00-03:59",
      "shift_start": "2026-01-01T00:00:00",
      "shift_end": "2026-01-01T04:00:00",
      "predicted_trips": 412.4,
      "baseline_trips": 398.0,
      "interval_lower": 348.2,
      "interval_upper": 476.6,
      "interval_level": 0.80
    }
  ],
  "prediction_interval": {
    "level": 0.80,
    "calibration_method": "split_conformal_by_tier_shift",
    "backtest_empirical_coverage": 0.81
  },
  "warnings": []
}
```

- For `sparse` / zero-trip zones (`103`, `104`, `110`) or special zones (`264`, `265`), `warnings` contains an explicit message (e.g., `"Zone 110 has zero historical trips in the training window; forecast is low-confidence."`).
- `baseline_trips` is included alongside every `predicted_trips` entry (aligning with FR-2.02 / NFR-04).
- All numeric examples above are **illustrative schema examples**, not model outputs. Full responses contain `horizon_hours` items in `hourly` (default `168`) and `horizon_hours / 4` complete blocks in `shifts` (default `42`).

#### Error Response Schema (`404` / `422` / `503`)

```json
{
  "error_code": "UNKNOWN_ZONE",
  "detail": "zone_id 999 not found in dim_zones (valid range: 1-265).",
  "request_id": "b6d1f3e8-4a20-4c9a-9e2b-1a2b3c4d5e6f"
}
```

*(Standard FastAPI `422` validation errors will either use the default handler or a unified exception handler returning the schema above — decided during API implementation and covered by `httpx`/`TestClient` tests.)*

### 6.5 API Tests and Verification

- `GET /health` returns `200` when model is loaded; `503` when missing.
- `GET /version` returns required metadata fields matching the loaded artifact.
- `GET /forecasts/161` returns 168 hourly rows + 42 shift rows (CR-2), all non-negative, with `interval_lower <= predicted_trips <= interval_upper` (or clipped bounds satisfied) and valid ISO timestamps.
- `GET /forecasts/999` returns `404`; `GET /forecasts/abc` and `horizon_hours=0` / `horizon_hours=169` return `422`.
- Latency smoke check across 3 zones (AC-2.3) recorded in release notes (p95 `< 300 ms`).

---

## 7. Risks, Limitations, and Planned ADRs

| Risk / Limitation | Impact | Mitigation |
|---|---|---|
| **Subtle temporal leakage** | Inflated backtest metrics; fails NFR-03 / AC-2.2 | Lag floor $\ge 168\text{h}$, fold-scoped `zone_tier`/calibrators, automated truncation-invariance test. |
| **Sparse / zero-trip zones** | Unstable error ratios and noisy intervals | Use zero-filled spine, MAE/WAPE (never MAPE), global LightGBM sharing strength across zones, explicit tier reporting & API warnings. |
| **DST wall-clock anomalies** | Missing `2025-03-09 02:00`; doubled `2025-11-02 01:00` | Flag DST dates in features; document in `docs/decisions/0002-dst-handling.md`; call out Fold 3 effect. |
| **TLC publication lag** | Live feed lags weeks behind real time | Document replay assumption in model card; warn against deploying unchanged on delayed drops. |
| **Shift interval miscalibration** | Actual coverage far from 80% | Calibrate directly on shift-level out-of-fold residuals per `(zone_tier, shift_id)` rather than summing hourly quantiles. |
| **Hyperparameter tuning overrun** | Misses release deadline | Cap tuning time; fix evaluation splits before tuning; favor simple, well-evaluated models (PRD Section 11). |
| **Missing client-specific spec** | Fails FR-2.08 / AC-2.5 | Populate Section 2.3 from LogicVeda Team Workspace before mentor approval. |

**Planned decision records (`/docs/decisions/`):**
- `0002-dst-handling.md` — naive local wall-clock spine vs. UTC conversion.
- `0003-sparse-zone-tiering.md` — tier thresholds and handling of zones `103`, `104`, `110`, `264`, `265`.
- `0004-prediction-interval-calibration.md` — nominal level (`80%` vs `90%`) and conformal calibration grouping.

---

## 8. Requirements Traceability

| Requirement | Covered by Section | Verification |
|---|---|---|
| **M2.1** (Design doc approved) | Sections 1–10 | Written mentor approval in Section 10 / PR |
| **FR-2.01** (Feature pipeline + holidays) | Section 3 | Unit tests + truncation-invariance test + feature table |
| **FR-2.02** (Seasonal-naive baseline first) | Section 5.1 | Logged first in MLflow & shown alongside every model |
| **FR-2.03** (Two model families) | Section 5.3 | LightGBM vs `statsmodels` vs seasonal-naive |
| **FR-2.04** (Rolling-origin $\ge 3$ folds + segments) | Sections 2.4, 4.2 | 4 expanding folds + final holdout, segmented report |
| **FR-2.05** (MLflow tracking) | Section 5.3 | Parameters, data version, metrics, artifacts |
| **FR-2.06** (FastAPI 7-day forecast + OpenAPI) | Section 6 | `pytest` API tests + `/docs` + p95 `< 300 ms` |
| **FR-2.07** (Model card) | Sections 2, 4.4, 7 | Drafted after backtest using segments & limitations |
| **FR-2.08 / AC-2.5** (Client-specific req) | Section 2.3 | `make districts` (`district_forecast_*.csv`), `tests/test_districts.py`, `tests/test_api.py` |
| **CR-2 / AC-2.4** (4-hour shifts + intervals) | Sections 2.2, 5.2, 6.4 | API shift payload + reported empirical coverage |
| **NFR-03 / AC-2.2** (No leakage) | Sections 3.1–3.4, 4.3 | Feature audit + truncation-invariance test |
| **NFR-05 / AC-2.3** (Performance) | Sections 4, 6.1, 6.5 | `< 15 min` pipeline; `< 300 ms` p95 API |

---

## 9. Change Log

| Version | Date | Author | Summary |
|---|---|---|---|
| 1.1 (Draft) | 28 Dec 2026 | Team (FleetSense) | Populated Section 2.3 (client district-level target, evaluation, reproducible script, tests, and aggregation bias note). |

---

## 10. Mentor Approval

| Reviewer | Role | Status | Date | Notes / PR Link |
|---|---|---|---|---|
| *(TBD)* | Mentor | **Pending approval** | *(Pending — target was 9 Dec 2026)* | *(Add written approval note or link to approved PR/comment)* |

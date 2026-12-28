# FleetSense Phase 2 — Model Card (`lgbm_l1`, `v2.0.0`)

| Field | Value |
|---|---|
| **Model name** | `lgbm_l1` (LightGBM global panel regressor, `objective="regression_l1"`) |
| **Release** | `v2.0.0` |
| **MLflow experiment / run ID** | `fleetsense-phase2` / **`cf4273279cd14b5090ad681e7ca55516`** |
| **CR-2 shift-interval MLflow run ID** | `efa82927c73f461cb623196911ddfe60` (`lgbm_l1_cr2_shifts`) |
| **Selection decision** | [0003-model-selection.md](decisions/0003-model-selection.md) |
| **Feature time-window review** | [0002-feature-time-windows.md](decisions/0002-feature-time-windows.md) |
| **Interval calibration ADR** | [0004-prediction-interval-calibration.md](decisions/0004-prediction-interval-calibration.md) |
| **Random seed** | `42` |
| **Model artefact** | `lgbm_l1_fold_4.txt` (`2.85 MB` native LightGBM booster; served via GitHub Release `v2.0.0-serving`) |

---

## 1. Intended Use

- **Primary users:** MetroCab operations planners and shift leads scheduling taxis and couriers across New York City.
- **Task:** Predict hourly pickup demand (`trips`) per TLC taxi zone (`265` zones) for the next **7 days (`168` hours)**, aggregate predictions into **4-hour operational shifts** (`S1`–`S6`, `42` shifts/week) with nominal **80% prediction intervals** (**CR-2**), and roll zone forecasts up into **11 courier districts** (**FR-2.08**).
- **Out-of-scope uses:** Real-time surge pricing, individual driver/rider tracking or re-identification (forbidden by NFR-08), dispatch automation without human oversight during extreme weather/major events, or forecasting months outside normal TLC coverage without retraining.

---

## 2. Training Data

- **Source:** Public New York City TLC Yellow Taxi Trip Record Parquet files (`2025-01` through `2025-12`) and `taxi_zone_lookup.csv` (`265` zones).
- **Data version / fingerprint:** `tlc-yellow-2025-01..2025-12` (`data_sha256_12 = de0c55fd9014`).
- **Pre-feature validation & quarantine (`src/fleetsense/validation.py`):**
  - Raw rows in: **`48,722,602`**
  - Validated rows loaded: **`45,327,684`**
  - Quarantined rows (`trips_quarantine`, excluded everywhere): **`3,394,918`** (`6.97%` — `NEGATIVE_FARE`: `2,848,400`, `DROPOFF_NOT_AFTER_PICKUP`: `546,304`, `PICKUP_OUTSIDE_MONTH`: `214`)
- **Zero-filled zone-hour grid:** `265 × 8,760 = 2,321,400` rows (`921,394` zero-demand cells = `39.7%`, explicitly filled with `0`).
- **Special / zero-trip zones:** Zones `103`, `104`, `110` recorded `0` trips across 2025; zones `264` (`Unknown`) and `265` (`Outside of NYC`) are non-geographic and flagged in API warnings.
- **Training window & features:**
  - `35`-day warm-up (`2025-01-01`–`2025-02-04`) reserved for lag/rolling history; `lgbm_l1_fold_4.txt` trained on `2025-02-05 00:00` through `2025-11-30 23:00` (`1,901,640` rows).
  - `34` input features: deterministic calendar/cyclical/DST/US-federal-holiday flags, static `dim_zones` metadata, fold-scoped `zone_tier`, and demand lags/rolling summaries anchored strictly at `<= t - 168h` (verified leakage-free by automated truncation-invariance tests).
- **Hyperparameters:** `objective="regression_l1"`, `n_estimators=400`, `learning_rate=0.05`, `num_leaves=63`, `min_child_samples=50`, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.8`, `random_state=42`.

---

## 3. Metrics by Segment

Evaluated across **4 expanding-window Mon–Sun rolling-origin folds** (`fold_1`–`fold_4`, `178,080` zone-hour rows) against `seasonal_naive_168h` (`lag_168h`). Source tables: `reports/tables/model_comparison_*.csv` and `reports/tables/evaluation_*.csv`.

### 3.1 Overall comparison (all 4 folds, zone-hour)

| Model | MAE | RMSE | WAPE | Bias | Skill vs SN (MAE) |
|---|---:|---:|---:|---:|---:|
| `seasonal_naive_168h` | `6.4338` | `22.3080` | `0.3073` | `-2.7780` | `0.00%` |
| **`lgbm_l1` *(chosen)*** | **`5.3635`** | `18.0033` | **`0.2561`** | `-3.3800` | **`+16.64%`** |
| `statsmodels_stl_arima` | `5.3677` | **`16.7742`** | `0.2563` | **`-1.5180`** | `+16.57%` |
| `lgbm_poisson` | `5.4151` | `18.0677` | `0.2586` | `-2.7626` | `+15.83%` |

### 3.2 `lgbm_l1` by zone group (`zone_tier`, fold-scoped)

| Zone tier | Rows | MAE | SN MAE | Skill vs SN | RMSE | WAPE | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high` | `22,680` | `29.2666` | `34.5074` | `+15.19%` | `48.2838` | `0.2247` | `-20.5674` |
| `medium` | `28,728` | `6.5380` | `7.8433` | `+16.64%` | `11.7345` | `0.3097` | `-3.4752` |
| `low` | `102,312` | `1.0057` | `1.3341` | `+24.61%` | `2.9456` | `0.6153` | `-0.3418` |
| `sparse` | `24,360` | `0.0266` | `0.0532` | `+49.89%` | `0.1719` | `1.0014` | `-0.0265` |

### 3.3 `lgbm_l1` by hour band

| Hour band | Hours | MAE | SN MAE | Skill vs SN | RMSE | WAPE | Bias |
|---|---|---:|---:|---:|---:|---:|---:|
| `night` | `00–05` | `3.0332` | `3.9417` | `+23.05%` | `13.7594` | `0.4028` | `-1.6419` |
| `am_peak` | `06–09` | `4.3451` | `5.4201` | `+19.83%` | `12.0071` | `0.2713` | `-2.6782` |
| `midday` | `10–15` | `5.6141` | `6.2132` | `+9.64%` | `16.4316` | `0.2144` | `-3.8271` |
| `pm_peak` | `16–19` | `7.3461` | `8.5341` | `+13.92%` | `22.2893` | `0.2273` | `-4.8032` |
| `evening` | `20–23` | `7.5190` | `9.4164` | `+20.15%` | `24.7941` | `0.2813` | `-4.5954` |

### 3.4 `lgbm_l1` by rolling-origin fold

| Fold | Eval window | MAE | SN MAE | Skill vs SN | Beats SN? |
|---|---|---:|---:|---:|---|
| `fold_1` | `2025-09-01` – `2025-09-07` *(Labor Day)* | `6.2895` | `6.1718` | **`-1.91%`** | **No** |
| `fold_2` | `2025-10-06` – `2025-10-12` | `3.7355` | `4.4725` | `+16.48%` | Yes |
| `fold_3` | `2025-11-03` – `2025-11-09` *(post-DST)* | `3.5199` | `5.0193` | `+29.87%` | Yes |
| `fold_4` | `2025-12-01` – `2025-12-07` *(post-Thanksgiving)* | `7.9092` | `10.0717` | `+21.47%` | Yes |

### 3.5 CR-2 four-hour shift prediction intervals (nominal `80.0%`, strictly prior-fold calibrated on `fold_2`–`fold_4`)

| Level | Segment | Shifts | Coverage (PICP) | Mean width | Shift MAE | SN MAE | Skill vs SN |
|---|---|---:|---:|---:|---:|---:|---:|
| Zone overall | `all_oos_folds` | `33,390` | **`76.44%`** | `44.79` | `16.98` | `21.64` | `+21.55%` |
| Zone tier | `high` / `medium` / `low` / `sparse` | `4,284` / `5,334` / `19,194` / `4,578` | `62.89%` / `63.78%` / `79.34%` / `91.72%` | `249.27` / `55.85` / `6.69` / `0.33` | `95.64` / `20.62` / `2.43` / `0.10` | `120.95` / `26.36` / `3.29` / `0.17` | `+20.9%` / `+21.8%` / `+26.0%` / `+39.0%` |
| District overall | `all_oos_folds` | `1,386` | **`61.47%`** | `898.41` | `349.16` | `427.01` | `+18.23%` |

### 3.6 Client-specific requirement: Courier Districts (FR-2.08 / AC-2.5)

Rolled up across `265` taxi zones → `11` courier districts (`7,392` district-hour rows, `reports/tables/district_forecast_*.csv`):

| Model | District MAE | RMSE | WAPE | Bias | Skill vs SN |
|---|---:|---:|---:|---:|---:|
| `seasonal_naive_168h` | `114.4693` | `288.1495` | `0.2269` | `-66.9255` | `0.00%` |
| `lgbm_l1` *(served in API)* | `102.5506` | `237.1169` | `0.2033` | **`-81.4284`** | `+10.41%` |
| `lgbm_poisson` | `101.8413` | `236.6699` | `0.2019` | `-66.5535` | `+11.03%` |
| **`statsmodels_stl_arima`** | **`83.9856`** | **`178.5756`** | **`0.1665`** | **`-36.5690`** | **`+26.63%`** |

`lgbm_l1` beats `seasonal_naive_168h` in **all 11/11 districts** individually (ranging from `+3.35%` in `manhattan_uws` to `+31.63%` in `staten_island`; full breakdown in `reports/tables/district_forecast_eval.csv`), though its negative bias compounds when summed across 19–67 zones per district.

---

## 4. Known Weaknesses

1. **Public holidays with limited training history:** `lgbm_l1` loses to `seasonal_naive_168h` on `fold_1` (Labor Day, **`-1.91%`**) because only 12 months of history exist.
2. **Compounding negative bias on district rollups:** Optimizing L1 targets the conditional median rather than the conditional mean; on right-skewed trip counts this creates `-3.38` bias per zone-hour and **`-81.43`** bias per district-hour (where `statsmodels_stl_arima` achieves `MAE = 83.99` vs `lgbm_l1`'s `102.55`).
3. **Shift interval under-coverage in high-volume segments:** `high` (`62.89%`), `medium` (`63.78%`), and district totals (`61.47%`) fall below the nominal `80%` target due to cross-week residual shift and only `1–3` prior calibration weeks.
4. **No exogenous weather, flight, transit-disruption, or event features:** Unplanned storms, subway outages, concerts, or airport delays cannot be anticipated.
5. **DST wall-clock artifacts:** `2025-03-09 02:00` does not exist (zero-filled on spine); `2025-11-02 01:00` combines two wall-clock hours (`fold_3`).
6. **Sparse and non-geographic zones:** `37` zones have `< 1,000` annualized trips (`WAPE >= 1.0`); `103`, `104`, `110` have zero trips; `264`/`265` are non-geographic buckets.

---

## 5. When NOT to Trust the Forecast

Do **not** rely solely on point forecasts or 80% intervals during:
- **Major public holidays and holiday eves/weeks** (Labor Day, Thanksgiving week, Christmas/New Year's Eve) — apply manual ops buffers or blend with `statsmodels_stl_arima`.
- **Severe weather, transit strikes, parades, marathons, or stadium events** absent from calendar/lag features.
- **District-level staffing caps** without accounting for `lgbm_l1`'s downward aggregation bias (`-81.43` trips/district-hour on average — add buffer or inspect `interval_upper`!).
- **High-volume zones expecting strict 80% interval guarantees** (actual backtest coverage on `high`/`medium` tiers was `~63%`, not `80%`).
- **Real-world production deployment against delayed monthly TLC drops** without increasing the lag floor beyond `168h` to match actual data publication lag.
- **Zero-trip or special zones (`103`, `104`, `110`, `264`, `265`)** flagged in API `warnings[]`.

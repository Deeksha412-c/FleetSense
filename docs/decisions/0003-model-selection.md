# 0003: Phase 2 model selection (`lgbm_l1`)

**Date:** 28 Dec 2026
**Status:** Accepted for Phase 2 (`v2.0.0`)
**Related:** PRD `FR-2.02`, `FR-2.03`, `FR-2.04`, `FR-2.05`, `NFR-04`, `NFR-05`, `AC-2.1`; `docs/technical-design.md` Sections 2.4 & 5.3

## Decision

Select **`lgbm_l1`** (LightGBM global panel regressor, `objective="regression_l1"`) as the Phase 2 champion model for the FastAPI prediction service and CR-2 shift-forecast aggregation.

| Field | Value |
|---|---|
| **Chosen model** | `lgbm_l1` (gradient boosting, L1 / MAE objective) |
| **MLflow experiment** | `fleetsense-phase2` |
| **Chosen MLflow run ID** | **`cf4273279cd14b5090ad681e7ca55516`** |
| **Data version** | `tlc-yellow-2025-01..2025-12` (`data_sha256_12 = de0c55fd9014`, `2,321,400` spine rows, `45,327,684` trips) |
| **Random seed** | `42` |
| **Git SHA (at training)** | `5b26c17` |
| **Logged model artefact** | `lgbm_l1_fold_4.txt` (`2.85 MB` native LightGBM booster) + `feature_list.json` + comparison CSVs |

## MLflow run audit (all 4 runs verified)

Every run in `fleetsense-phase2` (`status = FINISHED`) logs parameters, `data_version`, `data_sha256_12`, `random_seed = 42`, `git_sha`, metrics (overall and per-fold), and artefacts:

| Model | MLflow Run ID | Params | Metrics | Model / Report Artefacts |
|---|---|---:|---:|---|
| **`lgbm_l1`** *(chosen)* | `cf4273279cd14b5090ad681e7ca55516` | 17 | 33 | `lgbm_l1_fold_4.txt`, `feature_list.json`, `model_comparison_*.csv` |
| `statsmodels_stl_arima` | `32a4fba19a984df19071d0e2762d80b2` | 17 | 33 | `statsmodels_ar1_params.csv`, `statsmodels_config.json`, `model_comparison_*.csv` |
| `lgbm_poisson` | `5fcb90c1cc704190a9e3ffb2c9c63bd5` | 17 | 33 | `lgbm_poisson_fold_4.txt`, `feature_list.json`, `model_comparison_*.csv` |
| `seasonal_naive_168h` | `7bf59872b63e4303a975a46dd9943686` | 15 | 26 | `tables/seasonal_naive_folds.csv`, `tables/seasonal_naive_by_segment.csv` |

*(No parameters, `data_version`, or `random_seed` values were missing from `seasonal_naive_168h` or any candidate run.)*

## Evidence across 4 rolling-origin folds (`178,080` zone-hours)

| Model | Overall MAE | RMSE | WAPE | Bias | Skill vs SN (MAE) | Folds beating SN | Segments beating SN (all 4 folds) |
|---|---:|---:|---:|---:|---:|---:|---|
| `seasonal_naive_168h` | `6.4338` | `22.3080` | `0.3073` | `-2.7780` | `0.00%` | — | baseline |
| **`lgbm_l1`** | **`5.3635`** | `18.0033` | **`0.2561`** | `-3.3800` | **`+16.64%`** | 3 / 4 | **9 / 9** (`4` tiers + `5` hour bands) |
| `statsmodels_stl_arima` | `5.3677` | **`16.7742`** | `0.2563` | **`-1.5180`** | **`+16.57%`** | 3 / 4 | 8 / 9 (misses `sparse`: `-0.71%`) |
| `lgbm_poisson` | `5.4151` | `18.0677` | `0.2586` | `-2.7626` | **`+15.83%`** | 3 / 4 | 8 / 9 (misses `sparse`: `-7.69%`) |

Per-fold MAE (`reports/tables/model_comparison_folds.csv`):

- `fold_1` (`2025-09-01`–`2025-09-07`, Labor Day): `SN = 6.1718` | `lgbm_l1 = 6.2895` (`-1.91%`) | `lgbm_poisson = 6.3502` (`-2.89%`) | **`statsmodels = 5.7674` (`+6.55%`)**
- `fold_2` (`2025-10-06`–`2025-10-12`, regular week): `SN = 4.4725` | **`lgbm_l1 = 3.7355` (`+16.48%`)** | `lgbm_poisson = 3.8169` (`+14.66%`) | `statsmodels = 4.7175` (`-5.48%`)
- `fold_3` (`2025-11-03`–`2025-11-09`, post-DST): `SN = 5.0193` | **`lgbm_l1 = 3.5199` (`+29.87%`)** | `lgbm_poisson = 3.9637` (`+21.03%`) | `statsmodels = 4.3416` (`+13.50%`)
- `fold_4` (`2025-12-01`–`2025-12-07`, post-Thanksgiving): `SN = 10.0717` | `lgbm_l1 = 7.9092` (`+21.47%`) | `lgbm_poisson = 7.5298` (`+25.24%`) | **`statsmodels = 6.6441` (`+34.03%`)**

## Rationale

1. **Primary metric winner**: `lgbm_l1` achieves the lowest overall MAE (`5.3635`) and lowest WAPE (`0.2561`), the primary metric locked in `docs/technical-design.md` Section 2.4 (`+16.64%` improvement over `seasonal_naive_168h`).
2. **Consistent segment performance**: `lgbm_l1` is the only candidate model that beats `seasonal_naive_168h` in every `zone_tier` (`high`, `medium`, `low`, `sparse`) and every `hour_band` (`night`, `am_peak`, `midday`, `pm_peak`, `evening`) across the combined backtest.
3. **Serving simplicity and latency (NFR-05)**: A single `2.85 MB` LightGBM text booster serves all 265 zones with millisecond inference (comfortably under the `< 300 ms` p95 API latency budget) and trains ~3.5× faster across 4 folds (`~102s`) than 265 per-zone `STLForecast + ARIMA` models (`~359s` across 8 worker processes).
4. **Known holiday limitation (honest evaluation, NFR-04)**: `lgbm_l1` trails `seasonal_naive_168h` on `fold_1` (Labor Day, `-1.91%`) and has larger overall negative bias (`-3.3800`) and RMSE (`18.0033`) than runner-up `statsmodels_stl_arima` (`RMSE = 16.7742`, `bias = -1.5180`). STL's `robust=True` downweighting handled holiday-shock weeks (`fold_1`, `fold_4`) better, whereas `lgbm_l1` dominated regular (`fold_2`) and post-DST (`fold_3`) weeks. A post-release `v2.1` experiment should test a lightweight blend of `lgbm_l1` and `statsmodels_stl_arima` (or `lgbm_l1` trained on multi-year holiday history).

## Alternatives considered and rejected

- **`statsmodels_stl_arima` (`32a4fba19a984df19071d0e2762d80b2`)**: Strong runner-up (`+0.0041` MAE behind `lgbm_l1`, lower RMSE and bias, strong on holiday shocks), but loses to seasonal-naive on `fold_2` (`-5.48%`) and `sparse` zones (`-0.71%`) and requires maintaining/re-fitting 265 separate per-zone models for serving.
- **`lgbm_poisson` (`5fcb90c1cc704190a9e3ffb2c9c63bd5`)**: Slightly lower bias (`-2.7626`) than `lgbm_l1`, but worse MAE (`5.4151`), worse RMSE (`18.0677`), and loses to seasonal-naive on `sparse` zones (`-7.69%`).
- **`seasonal_naive_168h` (`7bf59872b63e4303a975a46dd9943686`)**: Retained as mandatory benchmark (`FR-2.02`), not selected as serving model.
